//! Sparse Bateman matrix assembly from `NuclearDataBundle` and self-shielded microscopic XS
//! (`ATOME-SPEC-01` Secs. 4.1, 4.3, Eqs. 4.1–4.2, 4.7).

use std::collections::HashMap;

use atome_data::{CsrMatrixF64, NuclearDataBundle, SolverErr, ThField};
use atome_kernel::bateman::{validate_bateman_csr, validate_bateman_triplets};
use atome_kernel::csr::csr_row_range;
use atome_kernel::zai::is_lfp_zai;
use atome_neutronics::{BondarenkoXsProvider, ShieldedMicroXs};

use crate::{BatemanBuilder, CsrTriplet};

/// Exact conversion factor `1e-24 cm^2 / b` (`ATOME-SPEC-01` Eq. 4.2).
pub const BARN_TO_CM2: f64 = 1.0e-24;

/// Reserved ZAI nuclide identifiers used by poison-chain yield selection (`Te-135` -> `I-135`, `Nd-149` -> `Pm-149`).
pub const ZAI_TE135: u32 = 521_350;
pub const ZAI_I135: u32 = 531_350;
pub const ZAI_XE135: u32 = 541_350;
pub const ZAI_ND149: u32 = 601_490;
pub const ZAI_PM149: u32 = 611_490;
pub const ZAI_SM149: u32 = 621_490;

/// Fission-product yield representation used when building Bateman production rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldMode {
    /// Direct independent fission yields (MF=8 / MT=454) for explicit multi-nuclide chains.
    Independent,
    /// Cumulative fission yields (MF=8 / MT=459) for lumped / reduced decay chains.
    Cumulative,
}

/// Configuration for [`BundleBatemanBuilder`] and [`assemble_bateman_from_micro_xs`].
#[derive(Clone, Debug, PartialEq)]
pub struct BatemanOptions {
    pub yield_mode: YieldMode,
    /// When `true` under [`YieldMode::Independent`], automatically applies OpenMC-style chain reduction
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
    /// Registers an actinide-specific LFP mapping `(parent_zai, product_zai) -> lfp_zai`.
    pub fn map_lfp(&mut self, parent_zai: u32, product_zai: u32, lfp_zai: u32) {
        self.lfp_mapping.insert((parent_zai, product_zai), lfp_zai);
    }
}

impl Default for BatemanOptions {
    fn default() -> Self {
        Self {
            yield_mode: YieldMode::Independent,
            auto_poison_cumulative: true,
            lfp_mapping: HashMap::new(),
            apply_sph: true,
        }
    }
}

/// Interpolates the multi-energy fission yield weight `(e_lo, e_hi, w_hi)` in `ln(E)` at midpoint `e_mid`.
#[inline]
pub(crate) fn fission_yield_energy_bracket(energies_ev: &[f64], e_mid: f64) -> (usize, usize, f64) {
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
    let w = if e0 > 0.0 && e1 > e0 && e_mid > 0.0 {
        ((e_mid.ln() - e0.ln()) / (e1.ln() - e0.ln())).clamp(0.0, 1.0)
    } else {
        ((e_mid - e0) / (e1 - e0)).clamp(0.0, 1.0)
    };
    (idx, idx + 1, w)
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
pub fn assemble_bateman_from_micro_xs(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    micro_xs: &ShieldedMicroXs,
    zone_flux: &[f64],
    options: &BatemanOptions,
) -> Result<CsrMatrixF64, SolverErr> {
    let m = bundle.manifest();
    let ng = m.num_groups;
    let n_nuc = chain_zais.len();
    if n_nuc == 0 {
        return Err(SolverErr::InvalidInput(
            "chain_zais cannot be empty in assemble_bateman_from_micro_xs".to_string(),
        ));
    }
    if n_nuc >= u32::MAX as usize {
        return Err(SolverErr::InvalidInput(
            "chain_zais length >= u32::MAX".to_string(),
        ));
    }
    if zone_flux.len() != ng || zone_flux.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(SolverErr::InvalidInput(format!(
            "zone_flux length/domain invalid (expected {ng} finite non-negative groups)"
        )));
    }
    if micro_xs.n_nuclides != n_nuc || micro_xs.n_groups != ng || micro_xs.zais != chain_zais {
        return Err(SolverErr::InvalidInput(
            "ShieldedMicroXs dimension or ZAI ordering mismatch".to_string(),
        ));
    }

    let mut zai_to_row = HashMap::with_capacity(n_nuc);
    let mut nucs = Vec::with_capacity(n_nuc);
    for (row, &zai) in chain_zais.iter().enumerate() {
        if zai_to_row.insert(zai, row).is_some() {
            return Err(SolverErr::InvalidInput(format!(
                "duplicate ZAI {zai} in Bateman chain"
            )));
        }
        let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
            SolverErr::InvalidInput(format!("chain ZAI {zai} missing from bundle"))
        })?;
        nucs.push(nuc);
    }

    // Group midpoint energies for piecewise-linear ln(E) fission-yield interpolation.
    let group_mid_ev: Vec<f64> = (0..ng)
        .map(|g| {
            let e_hi = m.energy_bounds_ev[g];
            let e_lo = m.energy_bounds_ev[g + 1];
            (e_hi * e_lo).sqrt()
        })
        .collect();

    // Track direct decay parents within the tracked explicit nuclide chain for OpenMC-style
    // cumulative yield reduction when intermediate precursors are omitted.
    let mut tracked_decay_parents: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nuc];
    for (u, nuc_u) in nucs.iter().enumerate() {
        if nuc_u.decay_lambda_s_inv <= 0.0 {
            continue;
        }
        let db = &nuc_u.decay_branching;
        for k in 0..db.mode_id.len() {
            if db.mode_id[k] == 5 {
                continue;
            }
            let br = db.branching_ratios[k];
            if br <= 0.0 {
                continue;
            }
            if let Some(&dst_row) = zai_to_row.get(&db.target_zais[k])
                && dst_row != u
            {
                tracked_decay_parents[dst_row].push((u, br));
            }
        }
    }

    let mut row_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_nuc];
    let mut diag = vec![0.0_f64; n_nuc];
    let mut triplet_rows: Vec<u32> = Vec::new();
    let mut triplet_cols: Vec<u32> = Vec::new();

    for (j, nuc) in nucs.iter().enumerate() {
        let j_u32 = j as u32;
        let parent_zai = nuc.zai;
        let off_nuc = j * ng;

        // 1. Diagonal destruction rate: -(lambda_j + 1e-24 * sum_g sigma_dest[j, g] * phi[g])
        let mut dest_rate = 0.0_f64;
        for (g, &phi_g) in zone_flux.iter().enumerate() {
            dest_rate += BARN_TO_CM2 * micro_xs.sigma_dest[off_nuc + g] * phi_g;
        }
        diag[j] = -(nuc.decay_lambda_s_inv + dest_rate);
        triplet_rows.push(j_u32);
        triplet_cols.push(j_u32);

        let resolve_target = |raw_zai: u32| -> Option<(usize, u32, bool)> {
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
        };

        // 2. Radioactive decay branching (skip mode_id == 5 SF; handled via sf_yields below).
        if nuc.decay_lambda_s_inv > 0.0 {
            let db = &nuc.decay_branching;
            for k in 0..db.mode_id.len() {
                if db.mode_id[k] == 5 {
                    continue;
                }
                let br = db.branching_ratios[k];
                if br <= 0.0 {
                    continue;
                }
                if let Some((dst_row, _, _)) = resolve_target(db.target_zais[k])
                    && dst_row != j
                {
                    let val = br * nuc.decay_lambda_s_inv;
                    row_entries[dst_row].push((j_u32, val));
                    triplet_rows.push(dst_row as u32);
                    triplet_cols.push(j_u32);
                }
            }
        }

        // 3. Spontaneous fission fragment yields (y_SF * lambda_SF).
        if nuc.lambda_sf_s_inv > 0.0 && !nuc.fission_yields.sf_product_zais.is_empty() {
            for k in 0..nuc.fission_yields.sf_product_zais.len() {
                let y_sf = nuc.fission_yields.sf_yields[k];
                if y_sf <= 0.0 {
                    continue;
                }
                if let Some((dst_row, _, _)) = resolve_target(nuc.fission_yields.sf_product_zais[k])
                    && dst_row != j
                {
                    let val = y_sf * nuc.lambda_sf_s_inv;
                    row_entries[dst_row].push((j_u32, val));
                    triplet_rows.push(dst_row as u32);
                    triplet_cols.push(j_u32);
                }
            }
        }

        // 4. Neutron transmutation reactions (rx_id: 0=(n,g), 1=(n,2n), 2=(n,p), 3=(n,alpha), 4=(n,n'), 5=(n,3n)).
        let tb = &nuc.transmutation_branching;
        for t in 0..tb.rx_id.len() {
            let rx_id = tb.rx_id[t];
            if rx_id > 5 {
                return Err(SolverErr::InvalidInput(format!(
                    "unsupported transmutation rx_id {rx_id} on nuclide {parent_zai}"
                )));
            }
            if let Some((dst_row, _, _)) = resolve_target(tb.target_zais[t])
                && dst_row != j
            {
                let mut rx_rate = 0.0_f64;
                for (g, &phi_g) in zone_flux.iter().enumerate() {
                    if phi_g <= 0.0 {
                        continue;
                    }
                    let sigma_b = match rx_id {
                        0 => micro_xs.sigma_capture[off_nuc + g],
                        1 => micro_xs.sigma_n2n[off_nuc + g],
                        2 => micro_xs.sigma_np[off_nuc + g],
                        3 => micro_xs.sigma_nalpha[off_nuc + g],
                        4 => micro_xs.sigma_nn_prime[off_nuc + g],
                        5 => micro_xs.sigma_n3n[off_nuc + g],
                        _ => unreachable!(),
                    };
                    if sigma_b > 0.0 {
                        let iso_br = tb.isomeric_ratios[t * ng + g];
                        rx_rate += BARN_TO_CM2 * sigma_b * iso_br * phi_g;
                    }
                }
                if rx_rate > 0.0 {
                    row_entries[dst_row].push((j_u32, rx_rate));
                    triplet_rows.push(dst_row as u32);
                    triplet_cols.push(j_u32);
                }
            }
        }

        // 5. Energy-dependent induced fission yields summed into energy bins first for O(N_nuc * K_y) assembly.
        let fy = &nuc.fission_yields;
        let ne = fy.incident_energies_ev.len();
        let ky = fy.product_zais.len();
        if ne > 0 && ky > 0 {
            let mut fiss_bin_rates = vec![0.0_f64; ne];
            let mut any_fiss = false;
            for (g, &phi_g) in zone_flux.iter().enumerate() {
                let sf_g = micro_xs.sigma_fission[off_nuc + g];
                if phi_g > 0.0 && sf_g > 0.0 {
                    let rate_g = BARN_TO_CM2 * sf_g * phi_g;
                    let (e0, e1, w) =
                        fission_yield_energy_bracket(&fy.incident_energies_ev, group_mid_ev[g]);
                    if e0 == e1 || w == 0.0 {
                        fiss_bin_rates[e0] += rate_g;
                    } else {
                        fiss_bin_rates[e0] += (1.0 - w) * rate_g;
                        fiss_bin_rates[e1] += w * rate_g;
                    }
                    any_fiss = true;
                }
            }

            if any_fiss {
                // Build cumulative yields by tracked row per energy bin for OpenMC-style parent feed subtraction.
                let mut cum_by_row = vec![vec![0.0_f64; n_nuc]; ne];
                let mut has_direct_cum = vec![false; n_nuc];
                for (p, &raw_pz) in fy.product_zais.iter().enumerate() {
                    if let Some(&row) = zai_to_row.get(&raw_pz)
                        && let Some((_, _, false)) = resolve_target(raw_pz)
                    {
                        has_direct_cum[row] = true;
                        for (e, row_vec) in cum_by_row.iter_mut().enumerate() {
                            row_vec[row] = fy.cum_yields[e * ky + p];
                        }
                    }
                }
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

                for (p, &raw_pz) in fy.product_zais.iter().enumerate() {
                    if let Some((dst_row, resolved_pz, was_lfp_mapped)) = resolve_target(raw_pz)
                        && dst_row != j
                    {
                        let mut prod_rate = 0.0_f64;
                        if was_lfp_mapped {
                            // Mapped decay chains into an LFP MUST sum independent yields only
                            // so precursor cumulative yields are not counted once per chain member.
                            for (e, &fr_e) in fiss_bin_rates.iter().enumerate() {
                                if fr_e > 0.0 {
                                    prod_rate += fr_e * fy.indep_yields[e * ky + p];
                                }
                            }
                        } else if is_lfp_zai(resolved_pz) {
                            let yields_flat = if options.yield_mode == YieldMode::Cumulative
                                || options.auto_poison_cumulative
                            {
                                &fy.cum_yields
                            } else {
                                &fy.indep_yields
                            };
                            for (e, &fr_e) in fiss_bin_rates.iter().enumerate() {
                                if fr_e > 0.0 {
                                    prod_rate += fr_e * yields_flat[e * ky + p];
                                }
                            }
                        } else {
                            let has_parents = !tracked_decay_parents[dst_row].is_empty();
                            if options.yield_mode == YieldMode::Cumulative {
                                if has_parents {
                                    return Err(SolverErr::InvalidInput(format!(
                                        "YieldMode::Cumulative double-counts ZAI {raw_pz} while decay precursor(s) are tracked; use YieldMode::Independent"
                                    )));
                                }
                                for (e, &fr_e) in fiss_bin_rates.iter().enumerate() {
                                    if fr_e > 0.0 {
                                        prod_rate += fr_e * fy.cum_yields[e * ky + p];
                                    }
                                }
                            } else if !options.auto_poison_cumulative {
                                for (e, &fr_e) in fiss_bin_rates.iter().enumerate() {
                                    if fr_e > 0.0 {
                                        prod_rate += fr_e * fy.indep_yields[e * ky + p];
                                    }
                                }
                            } else {
                                for (e, &fr_e) in fiss_bin_rates.iter().enumerate() {
                                    if fr_e > 0.0 {
                                        let y_cum = fy.cum_yields[e * ky + p];
                                        let y_ind = fy.indep_yields[e * ky + p];
                                        let parent_feed: f64 = tracked_decay_parents[dst_row]
                                            .iter()
                                            .map(|&(u, br)| br * cum_by_row[e][u])
                                            .sum();
                                        let y_eff = if y_cum > 0.0 {
                                            (y_cum - parent_feed).max(0.0)
                                        } else {
                                            y_ind
                                        };
                                        prod_rate += fr_e * y_eff;
                                    }
                                }
                            }
                        }
                        if prod_rate > 0.0 {
                            row_entries[dst_row].push((j_u32, prod_rate));
                            triplet_rows.push(dst_row as u32);
                            triplet_cols.push(j_u32);
                        }
                    }
                }
            }
        }
    }

    if !validate_bateman_triplets(n_nuc, &triplet_rows, &triplet_cols) {
        return Err(SolverErr::InvalidInput(
            "Bateman triplet indices failed C9 bounds invariant".to_string(),
        ));
    }

    // Emit canonical sorted Bateman CSR with explicit diagonal slot in every row.
    let mut indptr = Vec::with_capacity(n_nuc + 1);
    let mut indices = Vec::with_capacity(triplet_rows.len());
    let mut values = Vec::with_capacity(triplet_rows.len());

    for (r, entries) in row_entries.iter_mut().enumerate() {
        indptr.push(indices.len() as u32);
        entries.push((r as u32, diag[r]));
        entries.sort_unstable_by_key(|&(col, _)| col);

        for &(col, val) in entries.iter() {
            if !val.is_finite() {
                return Err(SolverErr::InvalidInput(format!(
                    "non-finite Bateman entry in row {r}, col {col}"
                )));
            }
            if indices.len() > *indptr.last().unwrap() as usize && *indices.last().unwrap() == col {
                let last_idx = values.len() - 1;
                values[last_idx] += val;
            } else {
                indices.push(col);
                values.push(val);
            }
        }
    }
    indptr.push(indices.len() as u32);

    if !validate_bateman_csr(n_nuc, &indptr, &indices) {
        return Err(SolverErr::InvalidInput(
            "assembled Bateman matrix failed C9 CSR invariant".to_string(),
        ));
    }

    Ok(CsrMatrixF64 {
        n_rows: n_nuc as u32,
        n_cols: n_nuc as u32,
        indptr,
        indices,
        values,
    })
}

/// Computes `max_j (|sum_k A_{kj}| / max(|A_{jj}|, 1e-300))` to verify closed-chain atom
/// conservation (`sum_k A_{kj} == 0`, `ATOME-SPEC-01` Proof P2).
pub fn check_closed_chain_column_balance(csr: &CsrMatrixF64) -> f64 {
    let n = csr.n_rows as usize;
    let mut col_sums = vec![0.0_f64; n];
    let mut diag_abs = vec![0.0_f64; n];
    for r in 0..n {
        let (s, e) = csr_row_range(&csr.indptr, r);
        for k in s..e {
            let c = csr.indices[k] as usize;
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
}

impl<'a> BundleBatemanBuilder<'a> {
    pub fn new(
        bundle: &'a NuclearDataBundle,
        chain_zais: Vec<u32>,
        zone_region_idx: Vec<usize>,
        zone_th_idx: Vec<usize>,
        options: BatemanOptions,
    ) -> Result<Self, SolverErr> {
        let n_nuc = chain_zais.len();
        if n_nuc == 0 {
            return Err(SolverErr::InvalidInput(
                "BundleBatemanBuilder requires non-empty chain_zais".to_string(),
            ));
        }
        if zone_region_idx.is_empty() || zone_region_idx.len() != zone_th_idx.len() {
            return Err(SolverErr::InvalidInput(
                "zone_region_idx and zone_th_idx must be non-empty and have equal length"
                    .to_string(),
            ));
        }
        let n_reg = bundle.manifest().region_ids.len();
        for (z, &reg) in zone_region_idx.iter().enumerate() {
            if reg >= n_reg {
                return Err(SolverErr::InvalidInput(format!(
                    "zone {z} region_idx {reg} >= n_reg {n_reg}"
                )));
            }
        }
        let xs_provider = BondarenkoXsProvider::new(bundle);
        Ok(Self {
            bundle,
            xs_provider,
            chain_zais,
            zone_region_idx,
            zone_th_idx,
            options,
        })
    }

    pub fn bundle(&self) -> &'a NuclearDataBundle {
        self.bundle
    }

    pub fn xs_provider(&self) -> &BondarenkoXsProvider<'a> {
        &self.xs_provider
    }

    pub fn chain_zais(&self) -> &[u32] {
        &self.chain_zais
    }

    pub fn num_zones(&self) -> usize {
        self.zone_region_idx.len()
    }

    pub fn zone_region_idx(&self, zone_id: usize) -> usize {
        self.zone_region_idx[zone_id]
    }

    pub fn zone_th_idx(&self, zone_id: usize) -> usize {
        self.zone_th_idx[zone_id]
    }

    pub fn options(&self) -> &BatemanOptions {
        &self.options
    }

    /// Assembles a canonical Bateman [`CsrMatrixF64`] for zone `zone_id` using current nuclide
    /// `densities`, uniform fuel/region temperature `temp_k`, and `zone_flux`.
    pub fn assemble_matrix_for_state(
        &self,
        zone_id: usize,
        temp_k: f64,
        densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrMatrixF64, SolverErr> {
        if zone_id >= self.zone_region_idx.len() {
            return Err(SolverErr::InvalidInput(format!(
                "zone_id {zone_id} out of bounds ({})",
                self.zone_region_idx.len()
            )));
        }
        if densities.len() != self.chain_zais.len() {
            return Err(SolverErr::InvalidInput(format!(
                "zone {zone_id} density length {} != chain len {}",
                densities.len(),
                self.chain_zais.len()
            )));
        }
        let reg_idx = self.zone_region_idx[zone_id];
        let temps_k = vec![temp_k; self.chain_zais.len()];
        let ones_sph;
        let sph_override = if self.options.apply_sph {
            None
        } else {
            ones_sph = vec![1.0_f64; self.bundle.manifest().num_groups];
            Some(ones_sph.as_slice())
        };
        let micro_xs = self.xs_provider.evaluate_cell_shielded_micro_xs(
            reg_idx,
            &self.chain_zais,
            densities,
            &temps_k,
            sph_override,
        )?;
        assemble_bateman_from_micro_xs(
            self.bundle,
            &self.chain_zais,
            &micro_xs,
            zone_flux,
            &self.options,
        )
    }
}

impl BatemanBuilder for BundleBatemanBuilder<'_> {
    fn assemble_csr(
        &self,
        zone_id: usize,
        th: &ThField,
        zone_densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrTriplet, SolverErr> {
        if zone_id >= self.zone_region_idx.len() {
            return Err(SolverErr::InvalidInput(format!(
                "zone_id {zone_id} out of bounds ({})",
                self.zone_region_idx.len()
            )));
        }
        let th_idx = self.zone_th_idx[zone_id];
        let temp_k = th
            .t_eff
            .get(th_idx)
            .ok_or_else(|| {
                SolverErr::InvalidInput(format!(
                    "zone {zone_id} th_idx {th_idx} out of bounds for ThField::t_eff (len {})",
                    th.t_eff.len()
                ))
            })?
            .get();
        let mat = self.assemble_matrix_for_state(zone_id, temp_k, zone_densities, zone_flux)?;
        Ok((mat.indptr, mat.indices, mat.values))
    }
}
