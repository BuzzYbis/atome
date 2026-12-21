// SPDX-License-Identifier: MIT

//! Breeding gain, breeding ratio, heavy-metal inventory, and specific burnup metrics
//! (`ATOME-SPEC-01` Sec. 4.2, Eqs. 4.4–4.6).
//!
//! Computes effective fissile reactivity and atom weights by propagating direct fissile weights
//! backward through short-lived non-SF beta-decay precursors (`T_1/2 <= cutoff`), then accumulates
//! per-zone reaction rates (`[1/s]`) across core and blanket zones to evaluate `IBG`, `EBG`, `BR`,
//! and `BR_atom`. Heavy-metal mass uses `Z >= 90` actinides with density in `atom/(b*cm)`.

use crate::DepletionError;
use std::collections::HashMap;

use atome_data::NuclearDataBundle;
use atome_kernel::zai::zai_decode_checked;
use atome_neutronics::ShieldedMicroXs;

use crate::bateman::{BARN_TO_CM2, transmutation_sigma_b};

// - constants section                                                                - //

/// Exact 2019 SI Avogadro constant (`mol^-1`).
pub const AVOGADRO_MOL_INV: f64 = 6.022_140_76e23;

/// Exact conversion factor `8.64e10 J/kgHM` per `GWd/tHM` (`ATOME-SPEC-01` Eq. 4.6).
pub const JOULE_PER_KG_PER_GWD_THM: f64 = 8.64e10;

/// Exact energy conversion `8.64e10 J` per `MWd` (`1e6 W * 86400 s`).
pub const JOULE_PER_MWD: f64 = 8.64e10;

// - structures section                                                               - //

/// Fissile reactivity-equivalence weights normalized to `Pu-239 = 1.0` (`ATOME-SPEC-01` Eq. 4.4),
/// paired with a short-lived precursor half-life cutoff (`precursor_half_life_cutoff_s`).
#[derive(Clone, Debug, PartialEq)]
pub struct BreedingWeights {
    /// Map from `ZAI` identifier to fissile reactivity equivalence weight.
    pub weights_by_zai: HashMap<u32, f64>,
    /// Maximum half-life `(s)` for short-lived beta-decay precursors (`U-239 -> Np-239 -> Pu-239`)
    /// so fissile production is credited at neutron capture into the precursor group at BOL.
    pub precursor_half_life_cutoff_s: f64,
}

impl Default for BreedingWeights {
    // required functions
    /// Standard fast-reactor reactivity equivalence weights (`Waltar 2012` / `ATOME-SPEC-01` Sec. 4.2):
    /// `U-233: 1.15`, `U-235: 0.77`, `Pu-239: 1.00`, `Pu-241: 1.40`, with a `30 d` precursor cutoff.
    fn default() -> Self {
        let mut weights_by_zai = HashMap::new();
        weights_by_zai.insert(922_330, 1.15);
        weights_by_zai.insert(922_350, 0.77);
        weights_by_zai.insert(942_390, 1.00);
        weights_by_zai.insert(942_410, 1.40);
        Self {
            weights_by_zai,
            precursor_half_life_cutoff_s: 30.0 * 86_400.0,
        }
    }
}

// - enumerations section                                                             - //

/// Core/blanket zone classification for decomposing `BR = 1 + IBG + EBG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneKind {
    /// Fissile driver core zone (contributes to `IBG`).
    Core,
    /// Fertile radial/axial blanket zone (contributes to `EBG`).
    Blanket,
}

/// Consistent reactivity-weighted and unweighted breeding metrics (`ATOME-SPEC-01` Eqs. 4.4–4.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreedingMetrics {
    /// Internal breeding gain inside driver core zones.
    pub ibg: f64,
    /// External breeding gain inside blanket zones.
    pub ebg: f64,
    /// Total breeding ratio `1 + IBG + EBG`.
    pub br: f64,
    /// Unweighted atomic breeding ratio `P / D`.
    pub br_atom: f64,
    /// Total integrated core + blanket fission reaction rate `[1/s]`.
    pub r_fiss_tot: f64,
    /// Total fissile atom production rate in core zones `[1/s]`.
    pub r_prod_core: f64,
    /// Total fissile atom destruction rate in core zones `[1/s]`.
    pub r_dest_core: f64,
    /// Total fissile atom production rate in blanket zones `[1/s]`.
    pub r_prod_blanket: f64,
    /// Total fissile atom destruction rate in blanket zones `[1/s]`.
    pub r_dest_blanket: f64,
}

// - functions section                                                                - //

/// Propagates direct fissile reactivity and atom weights backward through short-lived non-SF
/// decay precursors (`T_1/2 <= precursor_half_life_cutoff_s`), returning
/// `(is_direct_fissile, is_precursor, w_eff, atom_eff)`.
fn propagate_precursor_weights(
    nucs: &[&atome_data::NuclideData],
    zai_to_row: &HashMap<u32, usize>,
    weights: &BreedingWeights,
) -> (Vec<bool>, Vec<bool>, Vec<f64>, Vec<f64>) {
    let n_nuc = nucs.len();
    let mut is_direct_fissile = vec![false; n_nuc];
    let mut w_eff = vec![0.0_f64; n_nuc];
    let mut atom_eff = vec![0.0_f64; n_nuc];
    for (row, nuc) in nucs.iter().enumerate() {
        if let Some(&w) = weights.weights_by_zai.get(&nuc.zai)
            && w > 0.0
        {
            is_direct_fissile[row] = true;
            w_eff[row] = w;
            atom_eff[row] = 1.0;
        }
    }
    let ln2 = std::f64::consts::LN_2;
    let cutoff_s = weights.precursor_half_life_cutoff_s.max(0.0);
    // Fixed-point sweep converges in at most `n_nuc` passes on any acyclic decay graph regardless
    // of nuclide row ordering; `mode_id == 5` skips spontaneous fission.
    for _pass in 0..n_nuc {
        let mut changed = false;
        for (j, nuc) in nucs.iter().enumerate() {
            if is_direct_fissile[j] || nuc.decay_lambda_s_inv <= 0.0 {
                continue;
            }
            if (ln2 / nuc.decay_lambda_s_inv) > cutoff_s {
                continue;
            }
            let db = &nuc.decay_branching;
            let (mut nw, mut na) = (0.0_f64, 0.0_f64);
            for k in 0..db.mode_id.len() {
                if db.mode_id[k] == 5 {
                    continue;
                }
                let br = db.branching_ratios[k];
                if br > 0.0
                    && let Some(&dst_row) = zai_to_row.get(&db.target_zais[k])
                    && dst_row != j
                {
                    nw += br * w_eff[dst_row];
                    na += br * atom_eff[dst_row];
                }
            }
            // Convergence tolerance guards against rounding oscillation in cyclic chains.
            if (nw - w_eff[j]).abs() > 1.0e-15 || (na - atom_eff[j]).abs() > 1.0e-15 {
                w_eff[j] = nw;
                atom_eff[j] = na;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let is_precursor: Vec<bool> = (0..n_nuc)
        .map(|j| !is_direct_fissile[j] && w_eff[j] > 0.0)
        .collect();
    (is_direct_fissile, is_precursor, w_eff, atom_eff)
}

/// Per-zone integrated reaction-rate accumulators (`[1/s]`) for weighted and atomic breeding.
#[derive(Default)]
struct ZoneBreedingAccum {
    fiss_tot: f64,
    prod_w: f64,
    dest_w: f64,
    prod_atom: f64,
    dest_atom: f64,
}

/// Borrowed nuclide metadata and propagated precursor-weight tables for one breeding calculation.
struct PrecursorTable<'a> {
    nucs: &'a [&'a atome_data::NuclideData],
    zai_to_row: &'a HashMap<u32, usize>,
    is_direct_fissile: &'a [bool],
    is_precursor: &'a [bool],
    w_eff: &'a [f64],
    atom_eff: &'a [f64],
}

/// Accumulates total fission, fissile destruction, and fissile production rates (`[1/s]`) for a
/// single zone of volume `vol` (`[cm^3]`), indexing XS and isomeric arrays as `[j * ng + g]` /
/// `[t * ng + g]`.
fn accumulate_zone_breeding(
    tbl: &PrecursorTable<'_>,
    vol: f64,
    dens: &[f64],
    micro: &ShieldedMicroXs,
    flux: &[f64],
) -> Result<ZoneBreedingAccum, DepletionError> {
    let ng = flux.len();
    let mut acc = ZoneBreedingAccum::default();
    for (j, nuc) in tbl.nucs.iter().enumerate() {
        let nj = dens[j];
        if nj <= 0.0 {
            continue;
        }
        let mut fiss_rate_j = 0.0_f64;
        let mut neutron_dest_j = 0.0_f64;
        for (g, &phi_g) in flux.iter().enumerate() {
            let off = j * ng + g;
            fiss_rate_j += BARN_TO_CM2 * micro.sigma_fission[off] * phi_g * nj * vol;
            neutron_dest_j += BARN_TO_CM2 * micro.sigma_dest[off] * phi_g * nj * vol;
        }
        let decay_dest_j = nuc.decay_lambda_s_inv * nj * vol;
        acc.fiss_tot += fiss_rate_j;

        // Precursors are credited at formation, so only their neutron destruction counts as a loss
        // (decay destruction feeds the daughter fissile nuclide) and their decay production is
        // skipped below to avoid double-counting.
        if tbl.is_direct_fissile[j] {
            let tot_dest = decay_dest_j + neutron_dest_j;
            acc.dest_w += tbl.w_eff[j] * tot_dest;
            acc.dest_atom += tbl.atom_eff[j] * tot_dest;
        } else if tbl.is_precursor[j] {
            acc.dest_w += tbl.w_eff[j] * neutron_dest_j;
            acc.dest_atom += tbl.atom_eff[j] * neutron_dest_j;
        }

        if !tbl.is_precursor[j] && nuc.decay_lambda_s_inv > 0.0 {
            let db = &nuc.decay_branching;
            for k in 0..db.mode_id.len() {
                if db.mode_id[k] != 5
                    && let Some(&dst_row) = tbl.zai_to_row.get(&db.target_zais[k])
                    && dst_row != j
                    && tbl.w_eff[dst_row] > 0.0
                {
                    let prod = db.branching_ratios[k] * nuc.decay_lambda_s_inv * nj * vol;
                    acc.prod_w += tbl.w_eff[dst_row] * prod;
                    acc.prod_atom += tbl.atom_eff[dst_row] * prod;
                }
            }
        }

        let tb = &nuc.transmutation_branching;
        for t in 0..tb.rx_id.len() {
            let rx_id = tb.rx_id[t];
            let dst_opt = tbl
                .zai_to_row
                .get(&tb.target_zais[t])
                .copied()
                .filter(|&dst| dst != j && tbl.w_eff[dst] > 0.0);
            if let Some(dst_row) = dst_opt {
                let mut prod = 0.0_f64;
                for (g, &phi_g) in flux.iter().enumerate() {
                    let sig = transmutation_sigma_b(micro, rx_id, j * ng + g, nuc.zai)?;
                    prod += BARN_TO_CM2
                        * sig
                        * tb.isomeric_ratios[t * ng + g]
                        * phi_g
                        * nj
                        * vol;
                }
                acc.prod_w += tbl.w_eff[dst_row] * prod;
                acc.prod_atom += tbl.atom_eff[dst_row] * prod;
            } else if rx_id > 5 {
                return Err(DepletionError::InvalidInput(format!(
                    "unsupported transmutation rx_id {rx_id} on nuclide {}",
                    nuc.zai
                )));
            }
        }
    }
    Ok(acc)
}

/// Computes `IBG`, `EBG`, `BR = 1 + IBG + EBG`, and unweighted `BR_atom` from per-zone volumes,
/// nuclide densities, shielded micro XS, and group scalar fluxes.
///
/// # Errors
/// Returns [`DepletionError`] if zone slices mismatch, a chain ZAI or valid volume is invalid,
/// a transmutation channel ID is unsupported, or total fission rate is non-positive.
#[allow(
    clippy::too_many_arguments,
    reason = "public breeding-metrics API accepts explicit per-zone geometry, compositions, fluxes, and weights"
)]
pub fn compute_breeding_metrics(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    zone_kinds: &[ZoneKind],
    zone_volumes_cm3: &[f64],
    zone_densities: &[Vec<f64>],
    zone_micro_xs: &[ShieldedMicroXs],
    zone_fluxes: &[Vec<f64>],
    weights: &BreedingWeights,
) -> Result<BreedingMetrics, DepletionError> {
    let n_zones = zone_kinds.len();
    if n_zones == 0
        || zone_volumes_cm3.len() != n_zones
        || zone_densities.len() != n_zones
        || zone_micro_xs.len() != n_zones
        || zone_fluxes.len() != n_zones
    {
        return Err(DepletionError::InvalidInput(
            "compute_breeding_metrics zone slice lengths differ or are empty".to_string(),
        ));
    }
    let ng = bundle.manifest().num_groups;
    let n_nuc = chain_zais.len();
    let mut zai_to_row = HashMap::with_capacity(n_nuc);
    let mut nucs = Vec::with_capacity(n_nuc);
    for (row, &zai) in chain_zais.iter().enumerate() {
        if zai_to_row.insert(zai, row).is_some() {
            return Err(DepletionError::InvalidInput(format!(
                "duplicate ZAI {zai} in compute_breeding_metrics chain_zais"
            )));
        }
        let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
            DepletionError::InvalidInput(format!("chain ZAI {zai} missing from bundle"))
        })?;
        nucs.push(nuc);
    }

    let (is_direct_fissile, is_precursor, w_eff, atom_eff) =
        propagate_precursor_weights(&nucs, &zai_to_row, weights);
    let tbl = PrecursorTable {
        nucs: &nucs,
        zai_to_row: &zai_to_row,
        is_direct_fissile: &is_direct_fissile,
        is_precursor: &is_precursor,
        w_eff: &w_eff,
        atom_eff: &atom_eff,
    };

    let (mut r_fiss_tot, mut rw_net_core, mut rw_net_blanket) =
        (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut r_prod_core, mut r_dest_core, mut r_prod_blanket, mut r_dest_blanket) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for z in 0..n_zones {
        let vol = zone_volumes_cm3[z];
        if !vol.is_finite() || vol <= 0.0 {
            return Err(DepletionError::InvalidInput(format!(
                "zone {z} volume {vol} must be finite and > 0"
            )));
        }
        if zone_densities[z].len() != n_nuc || zone_fluxes[z].len() != ng {
            return Err(DepletionError::InvalidInput(
                "zone density or flux length mismatch in compute_breeding_metrics"
                    .to_string(),
            ));
        }
        let mxs = &zone_micro_xs[z];
        let expected_len = n_nuc * ng;
        if mxs.n_nuclides != n_nuc
            || mxs.n_groups != ng
            || mxs.zais != chain_zais
            || mxs.sigma_fission.len() != expected_len
            || mxs.sigma_dest.len() != expected_len
            || mxs.sigma_capture.len() != expected_len
            || mxs.sigma_n2n.len() != expected_len
            || mxs.sigma_np.len() != expected_len
            || mxs.sigma_nalpha.len() != expected_len
            || mxs.sigma_nn_prime.len() != expected_len
            || mxs.sigma_n3n.len() != expected_len
        {
            return Err(DepletionError::InvalidInput(format!(
                "zone {z} ShieldedMicroXs dimensions or ZAI ordering mismatch in compute_breeding_metrics"
            )));
        }
        let acc = accumulate_zone_breeding(
            &tbl,
            vol,
            &zone_densities[z],
            &zone_micro_xs[z],
            &zone_fluxes[z],
        )?;
        r_fiss_tot += acc.fiss_tot;
        match zone_kinds[z] {
            ZoneKind::Core => {
                rw_net_core += acc.prod_w - acc.dest_w;
                r_prod_core += acc.prod_atom;
                r_dest_core += acc.dest_atom;
            }
            ZoneKind::Blanket => {
                rw_net_blanket += acc.prod_w - acc.dest_w;
                r_prod_blanket += acc.prod_atom;
                r_dest_blanket += acc.dest_atom;
            }
        }
    }

    if r_fiss_tot <= 0.0 || !r_fiss_tot.is_finite() {
        return Err(DepletionError::InvalidInput(
            "compute_breeding_metrics: total fission rate must be > 0.0".to_string(),
        ));
    }

    let ibg = rw_net_core / r_fiss_tot;
    let ebg = rw_net_blanket / r_fiss_tot;
    let br = 1.0 + ibg + ebg;
    let tot_dest = r_dest_core + r_dest_blanket;
    let br_atom = if tot_dest > 0.0 {
        (r_prod_core + r_prod_blanket) / tot_dest
    } else {
        0.0
    };

    Ok(BreedingMetrics {
        ibg,
        ebg,
        br,
        br_atom,
        r_fiss_tot,
        r_prod_core,
        r_dest_core,
        r_prod_blanket,
        r_dest_blanket,
    })
}

/// Computes total heavy-metal mass in `kg` across all tracked actinides (`Z >= 90`) in `bundle`.
/// Note: atom density in `atom/(b*cm)` equals `1e24 atoms/cm^3`.
///
/// # Errors
/// Returns [`DepletionError`] if slice lengths differ, a chain ZAI is missing from `bundle`, or zone volume is invalid.
pub fn heavy_metal_mass_kg(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    zone_volumes_cm3: &[f64],
    zone_densities: &[Vec<f64>],
) -> Result<f64, DepletionError> {
    if zone_volumes_cm3.len() != zone_densities.len() {
        return Err(DepletionError::InvalidInput(
            "heavy_metal_mass_kg slice lengths differ".to_string(),
        ));
    }
    let mut amu_by_row = vec![None; chain_zais.len()];
    for (row, &zai) in chain_zais.iter().enumerate() {
        if let Some((z, _a, _m)) = zai_decode_checked(zai)
            && z >= 90
        {
            let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
                DepletionError::InvalidInput(format!(
                    "chain ZAI {zai} missing from bundle"
                ))
            })?;
            amu_by_row[row] = Some(nuc.atomic_mass_amu);
        }
    }

    let mut mass_kg = 0.0_f64;
    for (&vol, dens) in zone_volumes_cm3.iter().zip(zone_densities.iter()) {
        if dens.len() != chain_zais.len() || !vol.is_finite() || vol < 0.0 {
            return Err(DepletionError::InvalidInput(
                "invalid zone volume or density vector length in heavy_metal_mass_kg"
                    .to_string(),
            ));
        }
        for (row, &nk) in dens.iter().enumerate() {
            if !nk.is_finite() || nk < 0.0 {
                return Err(DepletionError::InvalidInput(format!(
                    "non-finite or negative nuclide density {nk} at row {row} in heavy_metal_mass_kg"
                )));
            }
            if let Some(amu) = amu_by_row[row] {
                let atoms = nk * 1.0e24 * vol;
                let mass_g = (atoms / AVOGADRO_MOL_INV) * amu;
                mass_kg += 1.0e-3 * mass_g;
            }
        }
    }
    Ok(mass_kg)
}

/// Evaluates specific burnup in `GWd/tHM` from integrated thermal energy `e_th_joules` and
/// initial heavy-metal mass `m_hm0_kg` (`ATOME-SPEC-01` Eq. 4.6).
///
/// # Errors
/// Returns [`DepletionError`] if `e_th_joules` is negative/non-finite or `m_hm0_kg <= 0`.
pub fn specific_burnup_gwd_per_thm(
    e_th_joules: f64,
    m_hm0_kg: f64,
) -> Result<f64, DepletionError> {
    if !e_th_joules.is_finite()
        || e_th_joules < 0.0
        || !m_hm0_kg.is_finite()
        || m_hm0_kg <= 0.0
    {
        return Err(DepletionError::InvalidInput(
            "specific_burnup_gwd_per_thm requires finite e_th_joules >= 0 and m_hm0_kg > 0"
                .to_string(),
        ));
    }
    Ok(e_th_joules / (JOULE_PER_KG_PER_GWD_THM * m_hm0_kg))
}

/// Evaluates heavy-metal consumption in `g / MWd` from mass loss `delta_m_hm_kg` (`m0 - m_t`)
/// and thermal energy `e_th_joules` (physical expectation `~ 1.05 g/MWd`).
///
/// # Errors
/// Returns [`DepletionError`] if inputs are non-finite or `e_th_joules <= 0`.
pub fn hm_consumption_g_per_mwd(
    delta_m_hm_kg: f64,
    e_th_joules: f64,
) -> Result<f64, DepletionError> {
    if !delta_m_hm_kg.is_finite() || !e_th_joules.is_finite() || e_th_joules <= 0.0 {
        return Err(DepletionError::InvalidInput(
            "hm_consumption_g_per_mwd requires finite inputs and e_th_joules > 0"
                .to_string(),
        ));
    }
    let e_mwd = e_th_joules / JOULE_PER_MWD;
    Ok((delta_m_hm_kg * 1.0e3) / e_mwd)
}
