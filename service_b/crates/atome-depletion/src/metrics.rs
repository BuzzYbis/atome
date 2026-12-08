//! Breeding gain, breeding ratio, heavy-metal inventory, and specific burnup metrics
//! (`ATOME-SPEC-01` Sec. 4.2, Eqs. 4.4–4.6).

use std::collections::HashMap;

use atome_data::{NuclearDataBundle, SolverErr};
use atome_kernel::zai::zai_decode_checked;
use atome_neutronics::ShieldedMicroXs;

use crate::bateman::BARN_TO_CM2;

/// Exact 2019 SI Avogadro constant (`mol^-1`).
pub const AVOGADRO_MOL_INV: f64 = 6.022_140_76e23;

/// Exact conversion factor `8.64e10 J/kgHM` per `GWd/tHM` (`ATOME-SPEC-01` Eq. 4.6).
pub const JOULE_PER_KG_PER_GWD_THM: f64 = 8.64e10;

/// Fissile reactivity-equivalence weights normalized to `Pu-239 = 1.0` (`ATOME-SPEC-01` Eq. 4.4),
/// paired with a short-lived precursor half-life cutoff (`precursor_half_life_cutoff_s`).
#[derive(Clone, Debug, PartialEq)]
pub struct BreedingWeights {
    pub weights_by_zai: HashMap<u32, f64>,
    /// Maximum half-life `(s)` for short-lived beta-decay precursors (`U-239 -> Np-239 -> Pu-239`)
    /// so fissile production is credited at neutron capture into the precursor group at BOL.
    pub precursor_half_life_cutoff_s: f64,
}

impl Default for BreedingWeights {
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

/// Core/blanket zone classification for decomposing `BR = 1 + IBG + EBG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneKind {
    Core,
    Blanket,
}

/// Consistent reactivity-weighted and unweighted breeding metrics (`ATOME-SPEC-01` Eqs. 4.4–4.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreedingMetrics {
    pub ibg: f64,
    pub ebg: f64,
    pub br: f64,
    pub br_atom: f64,
    pub r_fiss_tot: f64,
    pub r_prod_core: f64,
    pub r_dest_core: f64,
    pub r_prod_blanket: f64,
    pub r_dest_blanket: f64,
}

/// Computes `IBG`, `EBG`, `BR = 1 + IBG + EBG`, and unweighted `BR_atom` from per-zone volumes,
/// nuclide densities, shielded micro XS, and group scalar fluxes.
#[allow(clippy::too_many_arguments)]
pub fn compute_breeding_metrics(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    zone_kinds: &[ZoneKind],
    zone_volumes_cm3: &[f64],
    zone_densities: &[Vec<f64>],
    zone_micro_xs: &[ShieldedMicroXs],
    zone_fluxes: &[Vec<f64>],
    weights: &BreedingWeights,
) -> Result<BreedingMetrics, SolverErr> {
    let n_zones = zone_kinds.len();
    if n_zones == 0
        || zone_volumes_cm3.len() != n_zones
        || zone_densities.len() != n_zones
        || zone_micro_xs.len() != n_zones
        || zone_fluxes.len() != n_zones
    {
        return Err(SolverErr::InvalidInput(
            "compute_breeding_metrics zone slice lengths differ or are empty".to_string(),
        ));
    }
    let ng = bundle.manifest().num_groups;
    let n_nuc = chain_zais.len();
    let mut zai_to_row = HashMap::with_capacity(n_nuc);
    let mut nucs = Vec::with_capacity(n_nuc);
    for (row, &zai) in chain_zais.iter().enumerate() {
        zai_to_row.insert(zai, row);
        let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
            SolverErr::InvalidInput(format!("chain ZAI {zai} missing from bundle"))
        })?;
        nucs.push(nuc);
    }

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
    for _pass in 0..n_nuc {
        let mut changed = false;
        for (j, nuc) in nucs.iter().enumerate() {
            if is_direct_fissile[j] || nuc.decay_lambda_s_inv <= 0.0 {
                continue;
            }
            let half_life_s = ln2 / nuc.decay_lambda_s_inv;
            if half_life_s > cutoff_s {
                continue;
            }
            let db = &nuc.decay_branching;
            let mut nw = 0.0_f64;
            let mut na = 0.0_f64;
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

    let mut r_fiss_tot = 0.0_f64;
    let mut rw_net_core = 0.0_f64;
    let mut rw_net_blanket = 0.0_f64;
    let mut r_prod_core = 0.0_f64;
    let mut r_dest_core = 0.0_f64;
    let mut r_prod_blanket = 0.0_f64;
    let mut r_dest_blanket = 0.0_f64;

    for z in 0..n_zones {
        let vol = zone_volumes_cm3[z];
        if !vol.is_finite() || vol <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "zone {z} volume {vol} must be finite and > 0"
            )));
        }
        let dens = &zone_densities[z];
        let micro = &zone_micro_xs[z];
        let flux = &zone_fluxes[z];
        if dens.len() != n_nuc || flux.len() != ng {
            return Err(SolverErr::InvalidInput(
                "zone density or flux length mismatch in compute_breeding_metrics".to_string(),
            ));
        }

        let mut zone_prod_w = 0.0_f64;
        let mut zone_dest_w = 0.0_f64;
        let mut zone_prod_atom = 0.0_f64;
        let mut zone_dest_atom = 0.0_f64;

        for (j, nuc) in nucs.iter().enumerate() {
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
            r_fiss_tot += fiss_rate_j;

            if is_direct_fissile[j] {
                let tot_dest = decay_dest_j + neutron_dest_j;
                zone_dest_w += w_eff[j] * tot_dest;
                zone_dest_atom += atom_eff[j] * tot_dest;
            } else if is_precursor[j] {
                // Precursor losses other than decay remove atoms before reaching the fissile state.
                zone_dest_w += w_eff[j] * neutron_dest_j;
                zone_dest_atom += atom_eff[j] * neutron_dest_j;
            }

            // Production via decay (`mode_id != 5`) only from non-precursor parents; decays out of a
            // short-lived precursor group stay inside the group and do not create fresh fissile worth.
            if !is_precursor[j] && nuc.decay_lambda_s_inv > 0.0 {
                let db = &nuc.decay_branching;
                for k in 0..db.mode_id.len() {
                    if db.mode_id[k] == 5 {
                        continue;
                    }
                    if let Some(&dst_row) = zai_to_row.get(&db.target_zais[k])
                        && dst_row != j
                        && w_eff[dst_row] > 0.0
                    {
                        let prod = db.branching_ratios[k] * nuc.decay_lambda_s_inv * nj * vol;
                        zone_prod_w += w_eff[dst_row] * prod;
                        zone_prod_atom += atom_eff[dst_row] * prod;
                    }
                }
            }

            let tb = &nuc.transmutation_branching;
            for t in 0..tb.rx_id.len() {
                let rx_id = tb.rx_id[t];
                if rx_id > 5 {
                    return Err(SolverErr::InvalidInput(format!(
                        "unsupported transmutation rx_id {rx_id} on nuclide {}",
                        nuc.zai
                    )));
                }
                if let Some(&dst_row) = zai_to_row.get(&tb.target_zais[t])
                    && dst_row != j
                    && w_eff[dst_row] > 0.0
                {
                    let mut prod = 0.0_f64;
                    for (g, &phi_g) in flux.iter().enumerate() {
                        let off = j * ng + g;
                        let sig = match rx_id {
                            0 => micro.sigma_capture[off],
                            1 => micro.sigma_n2n[off],
                            2 => micro.sigma_np[off],
                            3 => micro.sigma_nalpha[off],
                            4 => micro.sigma_nn_prime[off],
                            5 => micro.sigma_n3n[off],
                            _ => unreachable!(),
                        };
                        prod +=
                            BARN_TO_CM2 * sig * tb.isomeric_ratios[t * ng + g] * phi_g * nj * vol;
                    }
                    zone_prod_w += w_eff[dst_row] * prod;
                    zone_prod_atom += atom_eff[dst_row] * prod;
                }
            }
        }

        match zone_kinds[z] {
            ZoneKind::Core => {
                rw_net_core += zone_prod_w - zone_dest_w;
                r_prod_core += zone_prod_atom;
                r_dest_core += zone_dest_atom;
            }
            ZoneKind::Blanket => {
                rw_net_blanket += zone_prod_w - zone_dest_w;
                r_prod_blanket += zone_prod_atom;
                r_dest_blanket += zone_dest_atom;
            }
        }
    }

    if r_fiss_tot <= 0.0 || !r_fiss_tot.is_finite() {
        return Err(SolverErr::InvalidInput(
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
pub fn heavy_metal_mass_kg(
    bundle: &NuclearDataBundle,
    chain_zais: &[u32],
    zone_volumes_cm3: &[f64],
    zone_densities: &[Vec<f64>],
) -> Result<f64, SolverErr> {
    if zone_volumes_cm3.len() != zone_densities.len() {
        return Err(SolverErr::InvalidInput(
            "heavy_metal_mass_kg slice lengths differ".to_string(),
        ));
    }
    let mut amu_by_row = vec![None; chain_zais.len()];
    for (row, &zai) in chain_zais.iter().enumerate() {
        if let Some((z, _a, _m)) = zai_decode_checked(zai)
            && z >= 90
        {
            let nuc = bundle.nuclide_by_zai(zai).ok_or_else(|| {
                SolverErr::InvalidInput(format!("chain ZAI {zai} missing from bundle"))
            })?;
            amu_by_row[row] = Some(nuc.atomic_mass_amu);
        }
    }

    let mut mass_kg = 0.0_f64;
    for (&vol, dens) in zone_volumes_cm3.iter().zip(zone_densities.iter()) {
        if dens.len() != chain_zais.len() || !vol.is_finite() || vol < 0.0 {
            return Err(SolverErr::InvalidInput(
                "invalid zone volume or density vector length in heavy_metal_mass_kg".to_string(),
            ));
        }
        for (row, &nk) in dens.iter().enumerate() {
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
pub fn specific_burnup_gwd_per_thm(e_th_joules: f64, m_hm0_kg: f64) -> Result<f64, SolverErr> {
    if !e_th_joules.is_finite() || e_th_joules < 0.0 || !m_hm0_kg.is_finite() || m_hm0_kg <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "specific_burnup_gwd_per_thm requires finite e_th_joules >= 0 and m_hm0_kg > 0"
                .to_string(),
        ));
    }
    Ok(e_th_joules / (JOULE_PER_KG_PER_GWD_THM * m_hm0_kg))
}

/// Evaluates heavy-metal consumption in `g / MWd` from mass loss `delta_m_hm_kg` (`m0 - m_t`)
/// and thermal energy `e_th_joules` (physical expectation `~ 1.05 g/MWd`).
pub fn hm_consumption_g_per_mwd(delta_m_hm_kg: f64, e_th_joules: f64) -> Result<f64, SolverErr> {
    if !delta_m_hm_kg.is_finite() || !e_th_joules.is_finite() || e_th_joules <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "hm_consumption_g_per_mwd requires finite inputs and e_th_joules > 0".to_string(),
        ));
    }
    let e_mwd = e_th_joules / 8.64e10;
    Ok((delta_m_hm_kg * 1.0e3) / e_mwd)
}
