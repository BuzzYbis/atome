// SPDX-License-Identifier: MIT

//! Sparse Bateman matrix assembly from `NuclearDataBundle` and self-shielded microscopic XS
//! (`ATOME-SPEC-01` Secs. 4.1, 4.3, Eqs. 4.1–4.2, 4.7).
//!
//! Builds the diagonal loss vector `-(lambda_j + 1e-24 * sum_g sigma_dest[j,g] * phi[g])`,
//! non-SF decay and spontaneous fission fragment production, neutron transmutation channels, and
//! induced fission yields with optional `OpenMC`-style cumulative chain reduction and parent-keyed
//! `LFP` remapping, finalized into canonical `C9` CSR (sorted columns, explicit diagonal).

use crate::DepletionError;
use std::collections::HashMap;

use atome_data::{CsrMatrixF64, NuclearDataBundle, NuclideData, ThField};
use atome_kernel::bateman::{validate_bateman_csr, validate_bateman_triplets};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::zai::is_lfp_zai;
use atome_neutronics::{BondarenkoXsProvider, ShieldedMicroXs};

use crate::{BatemanBuilder, CsrTriplet};

// - constants section                                                                - //

/// Exact conversion factor `1e-24 cm^2 / b` (`ATOME-SPEC-01` Eq. 4.2).
pub const BARN_TO_CM2: f64 = 1.0e-24;

/// Reserved `ZAI` identifier for Te-135 precursor.
pub const ZAI_TE135: u32 = 521_350;
/// Reserved `ZAI` identifier for I-135 precursor.
pub const ZAI_I135: u32 = 531_350;
/// Reserved `ZAI` identifier for Xe-135 saturable absorber.
pub const ZAI_XE135: u32 = 541_350;
/// Reserved `ZAI` identifier for Nd-149 precursor.
pub const ZAI_ND149: u32 = 601_490;
/// Reserved `ZAI` identifier for Pm-149 precursor.
pub const ZAI_PM149: u32 = 611_490;
/// Reserved `ZAI` identifier for Sm-149 saturable absorber.
pub const ZAI_SM149: u32 = 621_490;

// - enumerations section                                                             - //

/// Fission-product yield representation used when building Bateman production rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldMode {
    /// Direct independent fission yields (MF=8 / MT=454) for explicit multi-nuclide chains.
    Independent,
    /// Cumulative fission yields (MF=8 / MT=459) for lumped / reduced decay chains.
    Cumulative,
}

// - structures section                                                               - //

/// Configuration for [`BundleBatemanBuilder`] and [`assemble_bateman_from_micro_xs`].
#[derive(Clone, Debug, PartialEq)]
pub struct BatemanOptions {
    /// Whether tracked fission yields are treated as independent or cumulative.
    pub yield_mode: YieldMode,
    /// When `true` under [`YieldMode::Independent`], automatically applies `OpenMC`-style chain reduction
    /// (`y_cum(d) - sum_{p in tracked_parents(d)} br(p->d) * y_cum(p)`) for fission products whose
    /// decay precursors are omitted from the tracked nuclide chain (`ATOME-SPEC-01` Eq. 4.7), and uses
    /// cumulative yields for explicit LFP nuclides (`9900000..=9909999`).
    pub auto_poison_cumulative: bool,
    /// Parent-actinide-keyed mapping `(parent_zai, product_zai) -> lfp_zai` (`9900000..=9909999`),
    /// with `parent_zai == 0` accepted as an optional wildcard parent fallback.
    ///
    /// Products mapped onto an LFP use independent yields (`MF=8/MT=454`) so chained decays inside
    /// an isobar are never double-counted.
    pub lfp_mapping: HashMap<(u32, u32), u32>,
    /// Apply bundle/custom SPH factors when shielding microscopic depletion cross sections.
    pub apply_sph: bool,
}

impl BatemanOptions {
    // functions
    /// Registers an actinide-specific LFP mapping `(parent_zai, product_zai) -> lfp_zai`.
    pub fn map_lfp(&mut self, parent_zai: u32, product_zai: u32, lfp_zai: u32) {
        self.lfp_mapping.insert((parent_zai, product_zai), lfp_zai);
    }
}

impl Default for BatemanOptions {
    // required functions
    fn default() -> Self {
        Self {
            yield_mode: YieldMode::Independent,
            auto_poison_cumulative: true,
            lfp_mapping: HashMap::new(),
            apply_sph: true,
        }
    }
}

// - functions section                                                                - //

/// Interpolates the multi-energy fission yield weight `(e_lo, e_hi, w_hi)` in `ln(E)` at midpoint `e_mid`.
#[inline]
pub(crate) fn fission_yield_energy_bracket(
    energies_ev: &[f64],
    e_mid: f64,
) -> (usize, usize, f64) {
    let ne = energies_ev.len();
    debug_assert!(ne >= 1);
    if ne == 1 || e_mid <= energies_ev[0] {
        return (0, 0, 0.0);
    }
    if e_mid >= energies_ev[ne - 1] {
        return (ne - 1, ne - 1, 0.0);
    }
    let idx = match energies_ev.binary_search_by(|v| v.total_cmp(&e_mid)) {
        Ok(i) => return (i, i, 0.0),
        Err(i) => i.saturating_sub(1).min(ne - 2),
    };
    let e0 = energies_ev[idx];
    let e1 = energies_ev[idx + 1];
    // Interpolate linearly in `ln(E)` to match thermal-to-fast energy spacing; fall back to
    // linear `E` if any grid endpoint or midpoint is non-positive.
    let w = if e0 > 0.0 && e1 > e0 && e_mid > 0.0 {
        ((e_mid.ln() - e0.ln()) / (e1.ln() - e0.ln())).clamp(0.0, 1.0)
    } else {
        ((e_mid - e0) / (e1 - e0)).clamp(0.0, 1.0)
    };
    (idx, idx + 1, w)
}

/// Resolves `(parent_zai, raw_zai)` (or wildcard `(0, raw_zai)`) through `options.lfp_mapping`
/// into `(row, resolved_zai, was_lfp_mapped)`.
fn resolve_lfp_target(
    options: &BatemanOptions,
    parent_zai: u32,
    zai_to_row: &HashMap<u32, usize>,
    raw_zai: u32,
) -> Option<(usize, u32, bool)> {
    let explicit = options
        .lfp_mapping
        .get(&(parent_zai, raw_zai))
        .or_else(|| options.lfp_mapping.get(&(0, raw_zai)))
        .copied();
    let (mapped, was_lfp_mapped) = match explicit {
        Some(lfp) if lfp != raw_zai => (lfp, true),
        Some(same) => (same, false),
        None => (raw_zai, false),
    };
    zai_to_row
        .get(&mapped)
        .map(|&row| (row, mapped, was_lfp_mapped))
}

/// Extracts the microscopic cross section `[b]` for transmutation channel `rx_id` (`0..=5`) at
/// flat index `idx = j * ng + g` in `micro_xs`.
pub(crate) fn transmutation_sigma_b(
    micro_xs: &ShieldedMicroXs,
    rx_id: u8,
    idx: usize,
    parent_zai: u32,
) -> Result<f64, DepletionError> {
    match rx_id {
        0 => Ok(micro_xs.sigma_capture[idx]),
        1 => Ok(micro_xs.sigma_n2n[idx]),
        2 => Ok(micro_xs.sigma_np[idx]),
        3 => Ok(micro_xs.sigma_nalpha[idx]),
        4 => Ok(micro_xs.sigma_nn_prime[idx]),
        5 => Ok(micro_xs.sigma_n3n[idx]),
        _ => Err(DepletionError::InvalidInput(format!(
            "unsupported transmutation rx_id {rx_id} on nuclide {parent_zai}"
        ))),
    }
}

/// Per-row off-diagonal production buffers, diagonal loss rates (`[1/s]`), and triplet indices for
/// `C9` validation prior to CSR canonicalization.
struct BatemanTripletAccum {
    row_entries: Vec<Vec<(u32, f64)>>,
    diag: Vec<f64>,
    triplet_rows: Vec<u32>,
    triplet_cols: Vec<u32>,
}

impl BatemanTripletAccum {
    fn new(n_nuc: usize) -> Self {
        Self {
            row_entries: vec![Vec::new(); n_nuc],
            diag: vec![0.0_f64; n_nuc],
            triplet_rows: Vec::new(),
            triplet_cols: Vec::new(),
        }
    }

    /// Records an off-diagonal production rate (`[1/s]`) feeding `dst_row` from column `j_u32`.
    fn push_off_diag(
        &mut self,
        dst_row: usize,
        j_u32: u32,
        val: f64,
    ) -> Result<(), DepletionError> {
        self.row_entries[dst_row].push((j_u32, val));
        self.triplet_rows.push(usize_to_u32(dst_row)?);
        self.triplet_cols.push(j_u32);
        Ok(())
    }
}

/// Builds reverse decay adjacency `parents[daughter] = [(parent_row, br), ...]` over tracked
/// non-SF (`mode_id != 5`) decay edges for `OpenMC`-style fission-yield chain reduction.
fn collect_tracked_decay_parents(
    nucs: &[&NuclideData],
    zai_to_row: &HashMap<u32, usize>,
) -> Vec<Vec<(usize, f64)>> {
    let mut parents = vec![Vec::new(); nucs.len()];
    for (u, nuc_u) in nucs.iter().enumerate() {
        if nuc_u.decay_lambda_s_inv <= 0.0 {
            continue;
        }
        let db = &nuc_u.decay_branching;
        for k in 0..db.mode_id.len() {
            let br = db.branching_ratios[k];
            if db.mode_id[k] != 5
                && br > 0.0
                && let Some(&dst_row) = zai_to_row.get(&db.target_zais[k])
                && dst_row != u
            {
                parents[dst_row].push((u, br));
            }
        }
    }
    parents
}

/// Shared read-only inputs for per-nuclide Bateman column assembly (shielded XS, group flux
/// `[n/(cm^2*s)]`, geometric group midpoints `[eV]`, options, ZAI map, reverse decay adjacency).
struct BatemanAsmCtx<'a> {
    micro_xs: &'a ShieldedMicroXs,
    zone_flux: &'a [f64],
    group_mid_ev: &'a [f64],
    options: &'a BatemanOptions,
    zai_to_row: &'a HashMap<u32, usize>,
    tracked_decay_parents: &'a [Vec<(usize, f64)>],
    cached_cum_by_parent: Option<&'a [Option<Vec<Vec<f64>>>]>,
}

/// Emits off-diagonal column-`j` production rates (`[1/s]`) from radioactive decay (excluding
/// `mode_id == 5` SF), spontaneous fission yields, and neutron transmutation channels.
fn add_decay_sf_and_transmutation(
    j: usize,
    j_u32: u32,
    nuc: &NuclideData,
    ctx: &BatemanAsmCtx<'_>,
    acc: &mut BatemanTripletAccum,
) -> Result<(), DepletionError> {
    let ng = ctx.zone_flux.len();
    let off_nuc = j * ng;

    // Radioactive decay branching (skip mode_id == 5 SF; handled via sf_yields below).
    if nuc.decay_lambda_s_inv > 0.0 {
        let db = &nuc.decay_branching;
        for k in 0..db.mode_id.len() {
            let br = db.branching_ratios[k];
            if db.mode_id[k] != 5
                && br > 0.0
                && let Some((dst_row, _, _)) = resolve_lfp_target(
                    ctx.options,
                    nuc.zai,
                    ctx.zai_to_row,
                    db.target_zais[k],
                )
                && dst_row != j
            {
                acc.push_off_diag(dst_row, j_u32, br * nuc.decay_lambda_s_inv)?;
            }
        }
    }

    // Spontaneous fission fragment yields (y_SF * lambda_SF).
    if nuc.lambda_sf_s_inv > 0.0 && !nuc.fission_yields.sf_product_zais.is_empty() {
        for (&pz, &y_sf) in nuc
            .fission_yields
            .sf_product_zais
            .iter()
            .zip(&nuc.fission_yields.sf_yields)
        {
            if y_sf > 0.0
                && let Some((dst_row, _, _)) =
                    resolve_lfp_target(ctx.options, nuc.zai, ctx.zai_to_row, pz)
                && dst_row != j
            {
                acc.push_off_diag(dst_row, j_u32, y_sf * nuc.lambda_sf_s_inv)?;
            }
        }
    }

    // Neutron transmutation reactions.
    let tb = &nuc.transmutation_branching;
    for t in 0..tb.rx_id.len() {
        let rx_id = tb.rx_id[t];
        let dst_opt =
            resolve_lfp_target(ctx.options, nuc.zai, ctx.zai_to_row, tb.target_zais[t]);
        let mut rx_rate = 0.0_f64;
        for (g, &phi_g) in ctx.zone_flux.iter().enumerate() {
            let sigma_b =
                transmutation_sigma_b(ctx.micro_xs, rx_id, off_nuc + g, nuc.zai)?;
            if phi_g > 0.0 && sigma_b > 0.0 {
                rx_rate += BARN_TO_CM2 * sigma_b * tb.isomeric_ratios[t * ng + g] * phi_g;
            }
        }
        if rx_rate > 0.0
            && let Some((dst_row, _, _)) = dst_opt
            && dst_row != j
        {
            acc.push_off_diag(dst_row, j_u32, rx_rate)?;
        }
    }
    Ok(())
}

/// Builds `[energy_idx][row]` cumulative fission yields for `parent_zai`, propagating yields down
/// tracked decay edges to daughters that lack direct cumulative entries in the table.
fn build_cum_by_row(
    fy: &atome_data::FissionYields,
    parent_zai: u32,
    options: &BatemanOptions,
    zai_to_row: &HashMap<u32, usize>,
    tracked_decay_parents: &[Vec<(usize, f64)>],
) -> Vec<Vec<f64>> {
    let ne = fy.incident_energies_ev.len();
    let ky = fy.product_zais.len();
    let n_nuc = zai_to_row.len();
    let mut cum_by_row = vec![vec![0.0_f64; n_nuc]; ne];
    let mut has_direct_cum = vec![false; n_nuc];

    // Seed only unmapped rows so LFP-remapped independent yields never leak into parent-feed
    // subtraction for downstream tracked nuclides.
    for (p, &raw_pz) in fy.product_zais.iter().enumerate() {
        if let Some(&row) = zai_to_row.get(&raw_pz)
            && let Some((_, _, false)) =
                resolve_lfp_target(options, parent_zai, zai_to_row, raw_pz)
        {
            has_direct_cum[row] = true;
            for (e, row_vec) in cum_by_row.iter_mut().enumerate() {
                row_vec[row] = fy.cum_yields[e * ky + p];
            }
        }
    }
    // Fixed-point propagation fills cumulative yields for tracked intermediates absent from the
    // ENDF cumulative table so `y_cum(d) - sum br * y_cum(parent)` remains balanced.
    for _sweep in 0..n_nuc {
        let mut changed = false;
        for row in 0..n_nuc {
            if has_direct_cum[row] || tracked_decay_parents[row].is_empty() {
                continue;
            }
            for row_vec in &mut cum_by_row {
                let val: f64 = tracked_decay_parents[row]
                    .iter()
                    .map(|&(u, br)| br * row_vec[u])
                    .sum();
                if (val - row_vec[row]).abs() > 1.0e-15 {
                    row_vec[row] = val;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    cum_by_row
}

/// Evaluates the effective fission yield for flat table entry `ep_idx = e * ky + p` under
/// `LFP` mapping, `yield_mode`, and optional `OpenMC`-style cumulative chain reduction.
fn product_effective_yield(
    fy: &atome_data::FissionYields,
    ep_idx: usize,
    resolved_pz: u32,
    was_lfp_mapped: bool,
    options: &BatemanOptions,
    parents: &[(usize, f64)],
    cum_row_e: &[f64],
) -> f64 {
    if was_lfp_mapped {
        // Products folded onto an LFP must use independent yields so isobar decays are not
        // double-counted across multiple precursors mapping to the same lump.
        fy.indep_yields[ep_idx]
    } else if is_lfp_zai(resolved_pz) {
        if options.yield_mode == YieldMode::Cumulative || options.auto_poison_cumulative {
            fy.cum_yields[ep_idx]
        } else {
            fy.indep_yields[ep_idx]
        }
    } else if options.yield_mode == YieldMode::Cumulative {
        fy.cum_yields[ep_idx]
    } else if !options.auto_poison_cumulative {
        fy.indep_yields[ep_idx]
    } else {
        // OpenMC-style reduction subtracts production already accounted for by tracked parents.
        let y_cum = fy.cum_yields[ep_idx];
        if y_cum > 0.0 {
            let parent_feed: f64 = parents.iter().map(|&(u, br)| br * cum_row_e[u]).sum();
            (y_cum - parent_feed).max(0.0)
        } else {
            fy.indep_yields[ep_idx]
        }
    }
}

/// Bins group fission rates (`[1/s]`) across incident yield energies via `ln(E)` weights and
/// emits induced fission-product off-diagonals into column `j`.
fn add_induced_fission_yields(
    j: usize,
    j_u32: u32,
    nuc: &NuclideData,
    ctx: &BatemanAsmCtx<'_>,
    acc: &mut BatemanTripletAccum,
) -> Result<(), DepletionError> {
    let fy = &nuc.fission_yields;
    let ne = fy.incident_energies_ev.len();
    if ne == 0 || fy.product_zais.is_empty() {
        return Ok(());
    }
    let off_nuc = j * ctx.zone_flux.len();
    let mut fiss_bin_rates = vec![0.0_f64; ne];
    let mut any_fiss = false;
    for (g, &phi_g) in ctx.zone_flux.iter().enumerate() {
        let sf_g = ctx.micro_xs.sigma_fission[off_nuc + g];
        if phi_g > 0.0 && sf_g > 0.0 {
            let rate_g = BARN_TO_CM2 * sf_g * phi_g;
            let (e0, e1, w) = fission_yield_energy_bracket(
                &fy.incident_energies_ev,
                ctx.group_mid_ev[g],
            );
            if e0 == e1 || w == 0.0 {
                fiss_bin_rates[e0] += rate_g;
            } else {
                fiss_bin_rates[e0] += (1.0 - w) * rate_g;
                fiss_bin_rates[e1] += w * rate_g;
            }
            any_fiss = true;
        }
    }
    if !any_fiss {
        return Ok(());
    }

    let cum_owned;
    let cum_by_row: &[Vec<f64>] = if let Some(cached) =
        ctx.cached_cum_by_parent.and_then(|arr| arr[j].as_deref())
    {
        cached
    } else {
        cum_owned = build_cum_by_row(
            fy,
            nuc.zai,
            ctx.options,
            ctx.zai_to_row,
            ctx.tracked_decay_parents,
        );
        &cum_owned
    };
    for (p, &raw_pz) in fy.product_zais.iter().enumerate() {
        let Some((dst_row, resolved_pz, was_lfp_mapped)) =
            resolve_lfp_target(ctx.options, nuc.zai, ctx.zai_to_row, raw_pz)
        else {
            continue;
        };
        if dst_row == j {
            continue;
        }
        let parents = &ctx.tracked_decay_parents[dst_row];
        if !was_lfp_mapped
            && !is_lfp_zai(resolved_pz)
            && ctx.options.yield_mode == YieldMode::Cumulative
            && !parents.is_empty()
        {
            return Err(DepletionError::InvalidInput(format!(
                "YieldMode::Cumulative double-counts ZAI {raw_pz} while decay precursor(s) are tracked; use YieldMode::Independent"
            )));
        }
        let ky = fy.product_zais.len();
        let prod_rate: f64 = fiss_bin_rates
            .iter()
            .enumerate()
            .filter(|&(_, &fr_e)| fr_e > 0.0)
            .map(|(e, &fr_e)| {
                fr_e * product_effective_yield(
                    fy,
                    e * ky + p,
                    resolved_pz,
                    was_lfp_mapped,
                    ctx.options,
                    parents,
                    &cum_by_row[e],
                )
            })
            .sum();
        if prod_rate > 0.0 {
            acc.push_off_diag(dst_row, j_u32, prod_rate)?;
        }
    }
    Ok(())
}

/// Validates triplet bounds, injects explicit diagonal slots `(r, r)`, sorts and merges
/// duplicate columns per row, and returns a `C9`-canonical `CsrMatrixF64`.
fn finalize_bateman_csr(
    n_nuc: usize,
    mut acc: BatemanTripletAccum,
) -> Result<CsrMatrixF64, DepletionError> {
    if !validate_bateman_triplets(n_nuc, &acc.triplet_rows, &acc.triplet_cols) {
        return Err(DepletionError::InvalidInput(
            "Bateman triplet indices failed C9 bounds invariant".to_string(),
        ));
    }

    let mut indptr = Vec::with_capacity(n_nuc + 1);
    let mut indices = Vec::with_capacity(acc.triplet_rows.len());
    let mut values = Vec::with_capacity(acc.triplet_rows.len());

    for (r, entries) in acc.row_entries.iter_mut().enumerate() {
        let row_start = indices.len();
        indptr.push(usize_to_u32(row_start)?);
        entries.push((usize_to_u32(r)?, acc.diag[r]));
        entries.sort_unstable_by_key(|&(col, _)| col);

        for &(col, val) in entries.iter() {
            if !val.is_finite() {
                return Err(DepletionError::InvalidInput(format!(
                    "non-finite Bateman entry in row {r}, col {col}"
                )));
            }
            if indices.len() > row_start && indices.last() == Some(&col) {
                if let Some(last_v) = values.last_mut() {
                    *last_v += val;
                }
            } else {
                indices.push(col);
                values.push(val);
            }
        }
    }
    indptr.push(usize_to_u32(indices.len())?);

    if !validate_bateman_csr(n_nuc, &indptr, &indices) {
        return Err(DepletionError::InvalidInput(
            "assembled Bateman matrix failed C9 CSR invariant".to_string(),
        ));
    }

    let n_u32 = usize_to_u32(n_nuc)?;
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

/// Assembles the canonical `n_nuc x n_nuc` sparse Bateman matrix `A(phi)` from `NuclearDataBundle`,
/// pre-shielded microscopic cross sections [`ShieldedMicroXs`], and scalar group flux `zone_flux`.
///
/// Follows `ATOME-SPEC-01` Eqs. (4.1)–(4.2) & (4.7):
/// - `A_{jj} = -(lambda_j + 1e-24 * sum_g sigma_dest[j, g] * phi[g])` (`decay_lambda_s_inv` already
///   includes spontaneous fission, so `lambda_sf_s_inv` is NOT added a second time);
/// - Decay off-diagonals skip `mode_id == 5` (SF) and emit spontaneous fission fragments explicitly via
///   `lambda_sf_s_inv * sf_yields`;
/// - Guarantees sorted columns per row, explicit diagonal slots, and `C9` [`validate_bateman_csr`].
///
/// # Errors
/// Returns [`DepletionError`] if `chain_zais`, `zone_flux`, `micro_xs`, or nuclear data invariants fail validation.
pub fn assemble_bateman_from_micro_xs(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    micro_xs: &ShieldedMicroXs,
    zone_flux: &[f64],
    options: &BatemanOptions,
) -> Result<CsrMatrixF64, DepletionError> {
    let m = bundle.manifest();
    let ng = m.num_groups;
    let n_nuc = chain_zais.len();
    if n_nuc == 0 {
        return Err(DepletionError::InvalidInput(
            "chain_zais cannot be empty in assemble_bateman_from_micro_xs".to_string(),
        ));
    }
    if n_nuc >= u32_to_usize(u32::MAX) {
        return Err(DepletionError::InvalidInput(
            "chain_zais length >= u32::MAX".to_string(),
        ));
    }
    if zone_flux.len() != ng || zone_flux.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(DepletionError::InvalidInput(format!(
            "zone_flux length/domain invalid (expected {ng} finite non-negative groups)"
        )));
    }
    if micro_xs.n_nuclides != n_nuc
        || micro_xs.n_groups != ng
        || micro_xs.zais != chain_zais
    {
        return Err(DepletionError::InvalidInput(
            "ShieldedMicroXs dimension or ZAI ordering mismatch".to_string(),
        ));
    }

    let mut zai_to_row = HashMap::with_capacity(n_nuc);
    let mut nucs = Vec::with_capacity(n_nuc);
    for (row, &zai) in chain_zais.iter().enumerate() {
        if zai_to_row.insert(zai, row).is_some() {
            return Err(DepletionError::InvalidInput(format!(
                "duplicate ZAI {zai} in Bateman chain"
            )));
        }
        let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
            DepletionError::InvalidInput(format!("chain ZAI {zai} missing from bundle"))
        })?;
        nucs.push(nuc);
    }

    // Geometric group midpoints match logarithmic `ln(E)` interpolation over yield energy grids.
    let group_mid_ev: Vec<f64> = (0..ng)
        .map(|g| (m.energy_bounds_ev[g] * m.energy_bounds_ev[g + 1]).sqrt())
        .collect();
    let tracked_decay_parents = collect_tracked_decay_parents(&nucs, &zai_to_row);

    let ctx = BatemanAsmCtx {
        micro_xs,
        zone_flux,
        group_mid_ev: &group_mid_ev,
        options,
        zai_to_row: &zai_to_row,
        tracked_decay_parents: &tracked_decay_parents,
        cached_cum_by_parent: None,
    };

    assemble_bateman_with_ctx(&nucs, &ctx)
}

/// Core Bateman matrix assembly loop over precomputed chain tables in `ctx`.
fn assemble_bateman_with_ctx(
    nucs: &[&NuclideData],
    ctx: &BatemanAsmCtx<'_>,
) -> Result<CsrMatrixF64, DepletionError> {
    let n_nuc = nucs.len();
    let ng = ctx.zone_flux.len();
    let mut acc = BatemanTripletAccum::new(n_nuc);

    for (j, nuc) in nucs.iter().enumerate() {
        let j_u32 = usize_to_u32(j)?;
        let off_nuc = j * ng;
        let dest_rate: f64 = ctx
            .zone_flux
            .iter()
            .enumerate()
            .map(|(g, &phi_g)| BARN_TO_CM2 * ctx.micro_xs.sigma_dest[off_nuc + g] * phi_g)
            .sum();
        // `decay_lambda_s_inv` already includes `lambda_sf_s_inv`, so SF is not added twice.
        acc.diag[j] = -(nuc.decay_lambda_s_inv + dest_rate);
        acc.triplet_rows.push(j_u32);
        acc.triplet_cols.push(j_u32);

        add_decay_sf_and_transmutation(j, j_u32, nuc, ctx, &mut acc)?;
        add_induced_fission_yields(j, j_u32, nuc, ctx, &mut acc)?;
    }

    finalize_bateman_csr(n_nuc, acc)
}

/// Computes `max_j (|sum_k A_{kj}| / max(|A_{jj}|, 1e-300))` to verify closed-chain atom
/// conservation (`sum_k A_{kj} == 0`, `ATOME-SPEC-01` Proof P2).
#[must_use]
pub fn check_closed_chain_column_balance(csr: &CsrMatrixF64) -> f64 {
    let n = u32_to_usize(csr.n_rows);
    let mut col_sums = vec![0.0_f64; n];
    let mut diag_abs = vec![0.0_f64; n];
    for (r, _) in (0..n).enumerate() {
        let (s, e) = csr_row_range(&csr.indptr, r);
        for k in s..e {
            let c = u32_to_usize(csr.indices[k]);
            let v = csr.values[k];
            col_sums[c] += v;
            if c == r {
                diag_abs[c] = v.abs();
            }
        }
    }
    col_sums
        .iter()
        .zip(diag_abs.iter())
        // Floor `|A_{jj}|` at `1e-300` to guard stable nuclides under zero flux.
        .map(|(&cs, &da)| cs.abs() / da.max(1.0e-300))
        .fold(0.0_f64, f64::max)
}

/// [`BatemanBuilder`] backed by a validated [`NuclearDataBundle`] and cached PCHIP
/// [`BondarenkoXsProvider`] for runtime self-shielding per depletion zone.
pub struct BundleBatemanBuilder<'a> {
    bundle: &'a NuclearDataBundle,
    xs_provider: BondarenkoXsProvider<'a>,
    chain_zais: Vec<u32>,
    zone_region_idx: Vec<usize>,
    zone_th_idx: Vec<usize>,
    options: BatemanOptions,
    /// Precomputed chain tables invariant across zones and burnup steps.
    zai_to_row: HashMap<u32, usize>,
    nucs: Vec<&'a NuclideData>,
    group_mid_ev: Vec<f64>,
    tracked_decay_parents: Vec<Vec<(usize, f64)>>,
    cum_by_parent: Vec<Option<Vec<Vec<f64>>>>,
    ones_sph: Vec<f64>,
}

impl<'a> BundleBatemanBuilder<'a> {
    /// Constructs a zone Bateman matrix builder backed by `bundle`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `chain_zais` is empty, zone slices mismatch, or a region index is out of range.
    pub fn new(
        bundle: &'a NuclearDataBundle,
        chain_zais: Vec<u32>,
        zone_region_idx: Vec<usize>,
        zone_th_idx: Vec<usize>,
        options: BatemanOptions,
    ) -> Result<Self, DepletionError> {
        let n_nuc = chain_zais.len();
        if n_nuc == 0 {
            return Err(DepletionError::InvalidInput(
                "BundleBatemanBuilder requires non-empty chain_zais".to_string(),
            ));
        }
        if n_nuc >= u32_to_usize(u32::MAX) {
            return Err(DepletionError::InvalidInput(
                "chain_zais length >= u32::MAX".to_string(),
            ));
        }
        if zone_region_idx.is_empty() || zone_region_idx.len() != zone_th_idx.len() {
            return Err(DepletionError::InvalidInput(
                "zone_region_idx and zone_th_idx must be non-empty and have equal length"
                    .to_string(),
            ));
        }
        let m = bundle.manifest();
        let n_reg = m.region_ids.len();
        for (z, &reg) in zone_region_idx.iter().enumerate() {
            if reg >= n_reg {
                return Err(DepletionError::InvalidInput(format!(
                    "zone {z} region_idx {reg} >= n_reg {n_reg}"
                )));
            }
        }
        let mut zai_to_row = HashMap::with_capacity(n_nuc);
        let mut nucs = Vec::with_capacity(n_nuc);
        for (row, &zai) in chain_zais.iter().enumerate() {
            if zai_to_row.insert(zai, row).is_some() {
                return Err(DepletionError::InvalidInput(format!(
                    "duplicate ZAI {zai} in Bateman chain"
                )));
            }
            let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
                DepletionError::InvalidInput(format!(
                    "chain ZAI {zai} missing from bundle"
                ))
            })?;
            nucs.push(nuc);
        }
        let ng = m.num_groups;
        let group_mid_ev: Vec<f64> = (0..ng)
            .map(|g| (m.energy_bounds_ev[g] * m.energy_bounds_ev[g + 1]).sqrt())
            .collect();
        let tracked_decay_parents = collect_tracked_decay_parents(&nucs, &zai_to_row);
        let cum_by_parent: Vec<Option<Vec<Vec<f64>>>> = nucs
            .iter()
            .map(|nuc| {
                let fy = &nuc.fission_yields;
                if fy.incident_energies_ev.is_empty() || fy.product_zais.is_empty() {
                    None
                } else {
                    Some(build_cum_by_row(
                        fy,
                        nuc.zai,
                        &options,
                        &zai_to_row,
                        &tracked_decay_parents,
                    ))
                }
            })
            .collect();
        let ones_sph = vec![1.0_f64; ng];
        let xs_provider = BondarenkoXsProvider::new(bundle);
        Ok(Self {
            bundle,
            xs_provider,
            chain_zais,
            zone_region_idx,
            zone_th_idx,
            options,
            zai_to_row,
            nucs,
            group_mid_ev,
            tracked_decay_parents,
            cum_by_parent,
            ones_sph,
        })
    }

    /// Underlying evaluated nuclear data bundle.
    #[must_use]
    pub fn bundle(&self) -> &'a NuclearDataBundle {
        self.bundle
    }

    /// Cached Bondarenko self-shielding cross-section provider.
    #[must_use]
    pub fn xs_provider(&self) -> &BondarenkoXsProvider<'a> {
        &self.xs_provider
    }

    /// Tracked nuclide `ZAI` identifiers in canonical chain order.
    #[must_use]
    pub fn chain_zais(&self) -> &[u32] {
        &self.chain_zais
    }

    /// Number of configured depletion zones.
    #[must_use]
    pub fn num_zones(&self) -> usize {
        self.zone_region_idx.len()
    }

    /// Region index in the nuclear bundle for `zone_id`.
    #[must_use]
    pub fn zone_region_idx(&self, zone_id: usize) -> usize {
        self.zone_region_idx[zone_id]
    }

    /// Thermal-hydraulics cell index mapped to `zone_id`.
    #[must_use]
    pub fn zone_th_idx(&self, zone_id: usize) -> usize {
        self.zone_th_idx[zone_id]
    }

    /// Active Bateman assembly options.
    #[must_use]
    pub fn options(&self) -> &BatemanOptions {
        &self.options
    }

    /// Evaluates self-shielded microscopic cross sections for `zone_id` respecting `options.apply_sph`.
    pub(crate) fn evaluate_zone_micro_xs(
        &self,
        zone_id: usize,
        temp_k: f64,
        densities: &[f64],
    ) -> Result<ShieldedMicroXs, DepletionError> {
        if zone_id >= self.zone_region_idx.len() {
            return Err(DepletionError::InvalidInput(format!(
                "zone_id {zone_id} out of bounds ({})",
                self.zone_region_idx.len()
            )));
        }
        if densities.len() != self.chain_zais.len() {
            return Err(DepletionError::InvalidInput(format!(
                "zone {zone_id} density length {} != chain len {}",
                densities.len(),
                self.chain_zais.len()
            )));
        }
        let reg_idx = self.zone_region_idx[zone_id];
        let temps_k = vec![temp_k; self.chain_zais.len()];
        let sph_override = if self.options.apply_sph {
            None
        } else {
            Some(self.ones_sph.as_slice())
        };
        Ok(self.xs_provider.evaluate_cell_shielded_micro_xs(
            reg_idx,
            &self.chain_zais,
            densities,
            &temps_k,
            sph_override,
        )?)
    }

    /// Assembles a canonical Bateman [`CsrMatrixF64`] from pre-evaluated `micro_xs` using the
    /// builder's cached chain metadata and cumulative yield tables.
    pub(crate) fn assemble_matrix_from_micro_xs(
        &self,
        micro_xs: &ShieldedMicroXs,
        zone_flux: &[f64],
    ) -> Result<CsrMatrixF64, DepletionError> {
        let ng = self.bundle.manifest().num_groups;
        let n_nuc = self.chain_zais.len();
        if zone_flux.len() != ng || zone_flux.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(DepletionError::InvalidInput(format!(
                "zone_flux length/domain invalid (expected {ng} finite non-negative groups)"
            )));
        }
        if micro_xs.n_nuclides != n_nuc
            || micro_xs.n_groups != ng
            || micro_xs.zais != self.chain_zais
        {
            return Err(DepletionError::InvalidInput(
                "ShieldedMicroXs dimension or ZAI ordering mismatch".to_string(),
            ));
        }
        let ctx = BatemanAsmCtx {
            micro_xs,
            zone_flux,
            group_mid_ev: &self.group_mid_ev,
            options: &self.options,
            zai_to_row: &self.zai_to_row,
            tracked_decay_parents: &self.tracked_decay_parents,
            cached_cum_by_parent: Some(&self.cum_by_parent),
        };
        assemble_bateman_with_ctx(&self.nucs, &ctx)
    }

    /// Assembles a canonical Bateman [`CsrMatrixF64`] for zone `zone_id` using current nuclide
    /// `densities`, uniform fuel/region temperature `temp_k`, and `zone_flux`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `zone_id` or `densities` bounds fail, self-shielding fails, or assembly fails.
    pub fn assemble_matrix_for_state(
        &self,
        zone_id: usize,
        temp_k: f64,
        densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrMatrixF64, DepletionError> {
        let micro_xs = self.evaluate_zone_micro_xs(zone_id, temp_k, densities)?;
        self.assemble_matrix_from_micro_xs(&micro_xs, zone_flux)
    }
}

impl BatemanBuilder for BundleBatemanBuilder<'_> {
    fn assemble_csr(
        &self,
        zone_id: usize,
        th: &ThField,
        zone_densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrTriplet, DepletionError> {
        if zone_id >= self.zone_region_idx.len() {
            return Err(DepletionError::InvalidInput(format!(
                "zone_id {zone_id} out of bounds ({})",
                self.zone_region_idx.len()
            )));
        }
        let th_idx = self.zone_th_idx[zone_id];
        let temp_k = th
            .t_eff
            .get(th_idx)
            .ok_or_else(|| {
                DepletionError::InvalidInput(format!(
                    "zone {zone_id} th_idx {th_idx} out of bounds for ThField::t_eff (len {})",
                    th.t_eff.len()
                ))
            })?
            .get();
        let mat =
            self.assemble_matrix_for_state(zone_id, temp_k, zone_densities, zone_flux)?;
        Ok((mat.indptr, mat.indices, mat.values))
    }
}
