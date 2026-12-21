// SPDX-License-Identifier: MIT

//! `OpenMC` CE tally condensation, current-weighted `Sigma_t1`, and Legendre scatter handling.
//!
//! Reverses `OpenMC` ascending energy bins into Atome's descending group order (`ng - 1 - e`),
//! builds `P0`-`P3` anisotropic scattering tables from CE tallies or nuclear data bundles, and
//! provides exact reaction/region cross-section substitution helpers for attribution passes.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use atome_data::{CsrMatrixF64, Kelvin, MacroXsField, NuclearDataBundle, Pascal};
use atome_io::OpenMcTally;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_mesh::SpxRegionIndices;
use atome_neutronics::SnAnisoScatter;
use atome_th::{CoolantEos, SodiumFinkLeibowitz};

use super::ce_accuracy::KAPPA_FALLBACK_J;
use super::ce_diagnostics::region_display_name;
use super::openmc_decks::{
    ACC_SH_AXIAL, ACC_SH_BINS, ACC_TALLY_CHI, ACC_TALLY_CURRENT, ACC_TALLY_NUSCATTER,
    ACC_TALLY_RATES, HOM_MATERIAL_REGIONS,
};
use crate::benchmarks::spx_core::density_for_spx_region_in_bundle;

/// Number of `P_l` moments in [`ACC_TALLY_NUSCATTER`] (`legendre` order 3).
pub(super) const N_LEGENDRE: usize = 4;

/// Which `l >= 1` scattering moments the `S_N` CE run keeps (diagnostic decomposition).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnisoPart {
    /// Full `P_N` matrices.
    All,
    /// Within-group (`g -> g`) moments only.
    Diag,
    /// Cross-group (`g -> g'`, `g' != g`) moments only.
    OffDiag,
}

/// Total cross section `Sigma_t1` seen by the `l >= 1` flux moments in the CE-data solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SigT1Mode {
    /// Flux-weighted: `Sigma_t1 = Sigma_t0` (only the out-scatter `P1` transport correction).
    Flux,
    /// Current-weighted `Sigma_t1` from [`ACC_TALLY_CURRENT`], applied as an extended transport
    /// correction (`S_N` and `NEM` `SP3` use `Sigma_t1` in every `l >= 1` moment).
    Current,
    /// Current-weighted `Sigma_t1` in the `l = 1` moment only (consistent `P1`): `S_N` gets
    /// `Sigma_t0 - Sigma_t1` added to its within-group `P1` table, `NEM` only `Sigma_tr` / `D0`;
    /// the `l >= 2` moments keep `Sigma_t0`.
    CurrentL1,
    /// Current-weighted `Sigma_t1` with `s1_out` also scaled by `q = Sigma_t1 / Sigma_t0`
    /// (`Sigma_tr = Sigma_t1 - q * s1_out`), isolating the flux-weighted `s1_out` bias.
    CurrentS1,
}
/// `OpenMC` CE-condensed 33-group cross sections of one Atome region (Atome group order:
/// group 0 = highest energy).
#[derive(Clone, Debug)]
pub(crate) struct RegionCeXs {
    /// Tallied flux per group (per source particle, summed over the region's materials).
    pub flux: Vec<f64>,
    /// Relative 1-sigma uncertainty of the tallied flux per group.
    pub flux_rel_std: Vec<f64>,
    pub sig_t: Vec<f64>,
    pub sig_a: Vec<f64>,
    pub sig_f: Vec<f64>,
    pub nu_sig_f: Vec<f64>,
    pub inv_vel: Vec<f64>,
    /// `P0` nu-scatter matrix, dense `[dst * ng + src]`.
    pub s0: Vec<f64>,
    /// Full `P1` scatter matrix, dense `[dst * ng + src]`.
    pub s1: Vec<f64>,
    /// Full `P2` scatter matrix, dense `[dst * ng + src]`.
    pub s2: Vec<f64>,
    /// Full `P3` scatter matrix, dense `[dst * ng + src]`.
    pub s3: Vec<f64>,
    /// `P1` out-scatter per source group (transport correction).
    pub s1_out: Vec<f64>,
    /// `P2` within-group scatter.
    pub s2_diag: Vec<f64>,
    /// `P3` within-group scatter.
    pub s3_diag: Vec<f64>,
    /// Fission emission spectrum, normalized to 1 (all zero without fission).
    pub chi: Vec<f64>,
    /// Raw integrated Tally 5 flux over all groups (per source particle).
    pub tot_flux: f64,
    /// Raw integrated Tally 5 absorption rate over all groups (per source particle).
    pub tot_abs: f64,
    /// Raw integrated Tally 5 nu-fission production over all groups (per source particle).
    pub tot_nufiss: f64,
    /// Raw integrated `(n,2n) + 2*(n,3n)` net production (`sum s0 - (sig_t - sig_a)*flux`).
    pub tot_net_mult: f64,
}

// - functions section                                                                - //
/// Region index of an Atome region name in `lut`.
pub(super) fn lut_index_by_name(lut: SpxRegionIndices, name: &str) -> Option<usize> {
    Some(match name {
        "ic_mox" => lut.ic_mox,
        "oc_mox" => lut.oc_mox,
        "rad_blanket" => lut.rad_blanket,
        "ax_blanket" => lut.ax_blanket,
        "scp_abs" => lut.scp_abs,
        "scp_foll" => lut.scp_foll,
        "sac_abs" => lut.sac_abs,
        "dimep_dil" => lut.dimep_dil,
        "neutron_guide" => lut.neutron_guide,
        "steel_refl" => lut.steel_refl,
        "na_plenum" => lut.na_plenum,
        _ => return None,
    })
}

// - structures section                                                               - //
/// Accumulated rates of one region before division by the flux.
#[derive(Clone)]
/// Per-region accumulated reaction rates and Legendre scattering sums during `OpenMC` tally condensation.
struct RegionRates {
    flux: Vec<f64>,
    flux_var: Vec<f64>,
    total: Vec<f64>,
    absorption: Vec<f64>,
    fission: Vec<f64>,
    nu_fission: Vec<f64>,
    inv_vel: Vec<f64>,
    s: Vec<f64>,
    chi: Vec<f64>,
}

impl RegionRates {
    // constructors
    /// Allocates zero-initialized rate and `P0`-`P3` scatter buffers for `ng` energy groups.
    fn new(ng: usize) -> Self {
        Self {
            flux: vec![0.0; ng],
            flux_var: vec![0.0; ng],
            total: vec![0.0; ng],
            absorption: vec![0.0; ng],
            fission: vec![0.0; ng],
            nu_fission: vec![0.0; ng],
            inv_vel: vec![0.0; ng],
            s: vec![0.0; ng * ng * N_LEGENDRE],
            chi: vec![0.0; ng],
        }
    }
}

// - functions section                                                                - //
/// Condenses the accuracy-pass tallies of a `hom` statepoint into per-region 33-group cross
/// sections keyed by Atome region index. Materials that map to the same region (`dimep_dil` and
/// `neutron_guide` share one) are combined by summing their reaction rates and fluxes.
///
/// # Errors
/// Returns `Err` if a tally is missing or its bin count does not match 11 materials x `ng`.
#[allow(
    clippy::too_many_lines,
    reason = "condenses Tally 5/6/7 rates, full P1 scatter matrix, and integrated region balance"
)]
pub(crate) fn condense_region_xs(
    rates: &OpenMcTally,
    nuscatter: &OpenMcTally,
    chi: &OpenMcTally,
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<BTreeMap<usize, RegionCeXs>, String> {
    let n_mat = HOM_MATERIAL_REGIONS.len();
    if rates.n_bins != n_mat * ng || rates.n_scores != 6 {
        return Err(format!(
            "tally {ACC_TALLY_RATES}: {} bins x {} scores, expected {} x 6 (hom deck, {ng} groups)",
            rates.n_bins,
            rates.n_scores,
            n_mat * ng
        ));
    }
    if nuscatter.n_bins != n_mat * ng * ng * N_LEGENDRE || nuscatter.n_scores != 1 {
        return Err(format!(
            "tally {ACC_TALLY_NUSCATTER}: {} bins, expected {}",
            nuscatter.n_bins,
            n_mat * ng * ng * N_LEGENDRE
        ));
    }
    if chi.n_bins != n_mat * ng || chi.n_scores != 1 {
        return Err(format!(
            "tally {ACC_TALLY_CHI}: {} bins, expected {}",
            chi.n_bins,
            n_mat * ng
        ));
    }
    // OpenMC energy bins ascend; Atome group 0 is the highest energy.
    let grp = |e: usize| ng - 1 - e;
    let mut acc: BTreeMap<usize, RegionRates> = BTreeMap::new();
    for (m, name) in HOM_MATERIAL_REGIONS.iter().enumerate() {
        let r = lut_index_by_name(lut, name)
            .ok_or_else(|| format!("no Atome region for material '{name}'"))?;
        let a = acc.entry(r).or_insert_with(|| RegionRates::new(ng));
        for e in 0..ng {
            let g = grp(e);
            let b = m * ng + e;
            a.flux[g] += rates.mean(b, 0);
            a.flux_var[g] += rates.std(b, 0).powi(2);
            a.total[g] += rates.mean(b, 1);
            a.absorption[g] += rates.mean(b, 2);
            a.fission[g] += rates.mean(b, 3);
            a.nu_fission[g] += rates.mean(b, 4);
            a.inv_vel[g] += rates.mean(b, 5);
            a.chi[g] += chi.mean(m * ng + e, 0);
            for eo in 0..ng {
                let go = grp(eo);
                for l in 0..N_LEGENDRE {
                    let bin = ((m * ng + e) * ng + eo) * N_LEGENDRE + l;
                    a.s[(l * ng + go) * ng + g] += nuscatter.mean(bin, 0);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (r, a) in acc {
        let f_total: f64 = a.flux.iter().sum();
        if f_total <= 0.0 || !a.flux.iter().all(|f| f.is_finite()) {
            // Region absent from this preset: keep the bundle data.
            continue;
        }
        let per_flux = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&a.flux)
                .map(|(x, f)| if *f > 0.0 { x / f } else { 0.0 })
                .collect()
        };
        let mut s0 = vec![0.0; ng * ng];
        let mut s1 = vec![0.0; ng * ng];
        let mut s2 = vec![0.0; ng * ng];
        let mut s3 = vec![0.0; ng * ng];
        let mut s1_out = vec![0.0; ng];
        let mut s2_diag = vec![0.0; ng];
        let mut s3_diag = vec![0.0; ng];
        let sig_t = per_flux(&a.total);
        let sig_a = per_flux(&a.absorption);
        for src in 0..ng {
            let f = a.flux[src];
            if f <= 0.0 {
                continue;
            }
            for dst in 0..ng {
                s0[dst * ng + src] = a.s[dst * ng + src] / f;
                let v1 = a.s[(ng + dst) * ng + src] / f;
                s1[dst * ng + src] = v1;
                s1_out[src] += v1;
                s2[dst * ng + src] = a.s[(2 * ng + dst) * ng + src] / f;
                s3[dst * ng + src] = a.s[(3 * ng + dst) * ng + src] / f;
            }
            // Below the `(n,2n)` threshold (`src >= 3`, `E_upper <= 3.6788 MeV`), remove
            // analog `nu-scatter` vs track-length `(total - absorption)` MC noise.
            let st = sig_t[src];
            if src >= 3 && st > 0.0 {
                let target_col_sum = (st - sig_a[src]).max(0.0);
                let mut off_diag = 0.0_f64;
                for dst in 0..ng {
                    if dst != src {
                        off_diag += s0[dst * ng + src];
                    }
                }
                s0[src * ng + src] = (target_col_sum - off_diag).max(0.0);
            }
            // Analog `nu-scatter` vs track-length `total` can fluctuate past `sig_t` in
            // statistically empty thermal bins of a fast reactor; keep `sig_r = sig_t - s0[g,g] > 0`.
            if st > 0.0 && s0[src * ng + src] >= st * (1.0 - 1.0e-6) {
                let min_rem = sig_a[src].clamp(1.0e-6 * st, 0.5 * st);
                s0[src * ng + src] = (st - min_rem).max(0.0);
            }
            s2_diag[src] = s2[src * ng + src];
            s3_diag[src] = s3[src * ng + src];
        }
        let tot_flux = f_total;
        let tot_abs: f64 = a.absorption.iter().sum();
        let tot_nufiss: f64 = a.nu_fission.iter().sum();
        let tot_total: f64 = a.total.iter().sum();
        let tot_s0: f64 = (0..ng)
            .map(|src| {
                let col_sum: f64 = (0..ng).map(|dst| s0[dst * ng + src]).sum();
                col_sum * a.flux[src]
            })
            .sum();
        let tot_net_mult = tot_s0 - (tot_total - tot_abs);
        let chi_sum: f64 = a.chi.iter().sum();
        let chi_n = if chi_sum > 0.0 {
            a.chi.iter().map(|c| c / chi_sum).collect()
        } else {
            vec![0.0; ng]
        };
        out.insert(
            r,
            RegionCeXs {
                flux_rel_std: a
                    .flux_var
                    .iter()
                    .zip(&a.flux)
                    .map(|(v, f)| {
                        if *f > 0.0 {
                            v.sqrt() / f
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect(),
                sig_t,
                sig_a,
                sig_f: per_flux(&a.fission),
                nu_sig_f: per_flux(&a.nu_fission),
                inv_vel: per_flux(&a.inv_vel),
                flux: a.flux,
                s0,
                s1,
                s2,
                s3,
                s1_out,
                s2_diag,
                s3_diag,
                chi: chi_n,
                tot_flux,
                tot_abs,
                tot_nufiss,
                tot_net_mult,
            },
        );
    }
    Ok(out)
}

// - structures section                                                               - //
/// Which parts of the cross sections [`substitute_ce_xs`] replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent cross-section class switches composed by the telescoping attribution"
)]
pub(crate) struct XsClasses {
    /// `nu Sigma_f`, `chi`, `kappa Sigma_f`.
    pub fission: bool,
    /// `P0` scattering matrix.
    pub scatter: bool,
    /// `Sigma_t`, `Sigma_a`, `1/v`.
    pub total: bool,
    /// Transport terms of `SP3`: `Sigma_tr`, `Sigma_t2`, `D0`, `D2`.
    pub transport: bool,
}

impl XsClasses {
    // constants
    pub(crate) const NONE: Self = Self {
        fission: false,
        scatter: false,
        total: false,
        transport: false,
    };
    pub(crate) const ALL: Self = Self {
        fission: true,
        scatter: true,
        total: true,
        transport: true,
    };
}

// - functions section                                                                - //
/// Converts a dense row-major `ng x ng` scattering matrix (`[dst * ng + src]`) into `CSR`, dropping exact zeros.
pub(super) fn dense_to_csr(dense: &[f64], ng: usize) -> Result<CsrMatrixF64, String> {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row in 0..ng {
        for col in 0..ng {
            let v = dense[row * ng + col];
            if v != 0.0 || row == col {
                indices.push(usize_to_u32(col).map_err(|e| format!("csr col: {e:?}"))?);
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).map_err(|e| format!("csr ptr: {e:?}"))?);
    }
    let n = usize_to_u32(ng).map_err(|e| format!("csr n: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: n,
        n_cols: n,
        indptr,
        indices,
        values,
    })
}

// - constants section                                                                - //
/// Maximum relative 1-sigma flux uncertainty for substituting a group's `OpenMC` CE-condensed XS.
/// Groups below ~4 eV in a fast reactor carry `< 1e-6` of the flux and can have 0 or 1 MC hits;
/// keeping the bundle's clean XS in those empty tail groups avoids noisy negative removal / huge `D0`.
const MAX_CE_FLUX_REL_STD: f64 = 0.25;

// - functions section                                                                - //
/// Whether group `g` of `rx` is sampled well enough to replace the bundle's cross sections.
pub(super) fn ce_group_ok(rx: &RegionCeXs, g: usize) -> bool {
    rx.flux[g] > 0.0
        && rx.flux_rel_std[g].is_finite()
        && rx.flux_rel_std[g] <= MAX_CE_FLUX_REL_STD
}

/// The bundle's `P0` matrix `orig` with every well-sampled source column replaced by `rx`'s, and
/// the self-scatter diagonal capped so the removal `sig_t - s0[g,g]` stays positive against the
/// cell's current `sig_t` / `sig_a` (statistically empty thermal tail groups stay well-conditioned).
fn merged_scatter_csr(
    orig: &CsrMatrixF64,
    rx: &RegionCeXs,
    sig_t: &[f64],
    sig_a: &[f64],
    ng: usize,
) -> Result<CsrMatrixF64, String> {
    let mut s0 = vec![0.0; ng * ng];
    for row in 0..ng {
        let (start, end) = (
            u32_to_usize(orig.indptr[row]),
            u32_to_usize(orig.indptr[row + 1]),
        );
        for k in start..end {
            s0[row * ng + u32_to_usize(orig.indices[k])] = orig.values[k];
        }
    }
    for src in (0..ng).filter(|&src| ce_group_ok(rx, src)) {
        for dst in 0..ng {
            s0[dst * ng + src] = rx.s0[dst * ng + src];
        }
    }
    for g in 0..ng {
        let st = sig_t[g];
        if st > 0.0 && s0[g * ng + g] >= st * (1.0 - 1.0e-6) {
            let min_rem = sig_a[g].clamp(1.0e-6 * st, 0.5 * st);
            s0[g * ng + g] = (st - min_rem).max(0.0);
        }
    }
    dense_to_csr(&s0, ng)
}

/// Copy of `xs` with the `classes` parts replaced by the CE-condensed data of each cell's region
/// in `ce` and only for regions in `regions` (`None` = every region present in `ce`).
///
/// # Errors
/// Returns `Err` on a length mismatch or CSR index overflow.
pub(crate) fn substitute_ce_xs(
    xs: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    classes: XsClasses,
    regions: Option<&[usize]>,
) -> Result<MacroXsField, String> {
    let (nc, ng) = (xs.n_cells, xs.n_groups);
    if cell_regions.len() != nc {
        return Err(format!(
            "cell_regions has {} entries for {nc} cells",
            cell_regions.len()
        ));
    }
    let mut out = MacroXsField::with_capacity(xs.n_states(), nc, ng, xs.delayed_groups);
    let mut state_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        let old_s = xs.state_of_cell(c);
        let apply = regions.is_none_or(|rs| rs.contains(&r)) && ce.contains_key(&r);
        let key = (old_s, if apply { r } else { usize::MAX });
        if let Some(&new_s) = state_map.get(&key) {
            out.push_cell_state(new_s)
                .map_err(|e| format!("substitute_ce_xs push_cell_state: {e}"))?;
            continue;
        }
        let mut st = xs.extract_state(old_s);
        if apply && let Some(rx) = ce.get(&r) {
            let group_ok = |g: usize| ce_group_ok(rx, g);
            if classes.fission {
                for g in 0..ng {
                    if !group_ok(g) {
                        continue;
                    }
                    let old = st.nu_sig_f[g];
                    let new = rx.nu_sig_f[g];
                    let (kp, kd) = if old > 0.0 {
                        let ratio = new / old;
                        (
                            st.kappa_prompt_sig_f[g] * ratio,
                            st.kappa_decay_sig_f[g] * ratio,
                        )
                    } else {
                        (KAPPA_FALLBACK_J * rx.sig_f[g], 0.0)
                    };
                    st.nu_sig_f[g] = new;
                    st.kappa_prompt_sig_f[g] = kp;
                    st.kappa_decay_sig_f[g] = kd;
                }
                if rx.chi.iter().any(|&v| v > 0.0) {
                    st.chi.copy_from_slice(&rx.chi);
                }
            }
            if classes.total {
                for g in 0..ng {
                    if !group_ok(g) {
                        continue;
                    }
                    st.sig_t[g] = rx.sig_t[g];
                    st.sig_a[g] = rx.sig_a[g];
                    st.inv_vel[g] = rx.inv_vel[g];
                }
            }
            if classes.scatter {
                st.sig_s0 = std::sync::Arc::new(merged_scatter_csr(
                    xs.sig_s0_cell(c),
                    rx,
                    &st.sig_t,
                    &st.sig_a,
                    ng,
                )?);
            }
            if classes.transport {
                for g in 0..ng {
                    if !group_ok(g) {
                        continue;
                    }
                    let sig_t = rx.sig_t[g];
                    if sig_t <= 0.0 {
                        continue;
                    }
                    let min_tr = 0.05 * sig_t;
                    let pos_or = |v: f64| if v >= min_tr { v } else { sig_t };
                    let tr = pos_or(sig_t - rx.s1_out[g]);
                    let t2 = pos_or(sig_t - rx.s2_diag[g]);
                    let t3 = pos_or(sig_t - rx.s3_diag[g]);
                    st.sig_tr[g] = tr;
                    st.sig_t2[g] = t2;
                    st.d0[g] = 1.0 / (3.0 * tr);
                    st.d2[g] = 9.0 / (35.0 * t3);
                }
            }
        }
        let new_s = out
            .push_state_and_cell(&st)
            .map_err(|e| format!("substitute_ce_xs push_state: {e}"))?;
        state_map.insert(key, new_s);
    }
    Ok(out)
}

/// Reactivity difference `rho(k_to) - rho(k_from)` `[pcm]`.
pub(super) fn drho_pcm(k_from: f64, k_to: f64) -> f64 {
    (1.0 / k_from - 1.0 / k_to) * 1.0e5
}

/// Expands a `CSR` scattering matrix into a dense row-major `ng x ng` buffer (`[dst * ng + src]`).
fn csr_to_dense(m: &CsrMatrixF64, ng: usize) -> Vec<f64> {
    let mut dense = vec![0.0_f64; ng * ng];
    for row in 0..ng.min(usize::try_from(m.n_rows).unwrap_or(ng)) {
        let s = usize::try_from(m.indptr[row]).unwrap_or(0);
        let e = usize::try_from(m.indptr[row + 1]).unwrap_or(0);
        for (&col, &val) in m.indices[s..e].iter().zip(&m.values[s..e]) {
            let cu = usize::try_from(col).unwrap_or(ng);
            if cu < ng {
                dense[row * ng + cu] = val;
            }
        }
    }
    dense
}

/// Builds `P0..=P_{l_max}` anisotropic scattering tables per region from the nuclear data bundle
/// for discrete-ordinates (`S_N`) solves, weighting sodium density at `t_na_k` `[K]`.
pub(super) fn build_bundle_aniso_scatter(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    cell_regions: &[usize],
    xs_bundle: &MacroXsField,
    t_na_k: f64,
    l_max: usize,
) -> Result<SnAnisoScatter, String> {
    let ng = bundle.manifest().num_groups;
    let zais = &bundle.manifest().nuclide_zais;
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let n_na_pure = SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
        .map_err(|e| format!("Na atom density: {e:?}"))?;

    let mut reg_map: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        if reg_map.contains_key(&r) {
            continue;
        }
        let s0 = csr_to_dense(xs_bundle.sig_s0_cell(c), ng);
        let mut tables = vec![s0];
        for l in 1..=l_max {
            let mut acc = vec![0.0_f64; ng * ng];
            for nuc in bundle.nuclides_for_region(r) {
                if l >= nuc.scatter_l.len() {
                    continue;
                }
                let nk = density_for_spx_region_in_bundle(
                    r, lut, nuc.zai, zais, n_na_pure, 1.0,
                );
                if nk <= 0.0 {
                    continue;
                }
                let sl = &nuc.scatter_l[l];
                for dst in 0..ng.min(usize::try_from(sl.n_rows).unwrap_or(ng)) {
                    let s = usize::try_from(sl.indptr[dst]).unwrap_or(0);
                    let e = usize::try_from(sl.indptr[dst + 1]).unwrap_or(0);
                    for (&src_u, &v) in sl.indices[s..e].iter().zip(&sl.values[s..e]) {
                        let src = usize::try_from(src_u).unwrap_or(ng);
                        if src < ng {
                            acc[dst * ng + src] += nk * v;
                        }
                    }
                }
            }
            tables.push(acc);
        }
        reg_map.insert(r, tables);
    }
    SnAnisoScatter::from_region_tables(cell_regions, &reg_map, ng, l_max)
        .map_err(|e| format!("bundle SnAnisoScatter: {e:?}"))
}

// - constants section                                                                - //
/// Minimum `|J_tot| / sigma(J_tot)` of a bin's energy-integrated current for the bin to enter
/// `Sigma_t1` (its sign, the bin's weight, is then certain).
const SIG_T1_MIN_J_SIGMAS: f64 = 3.0;
/// Minimum coherence `sum s J / sum |J|` of a group for its `Sigma_t1` to be used (below it the
/// group's current is noise-dominated or not aligned with the total current).
const SIG_T1_MIN_COHERENCE: f64 = 0.5;
/// Accepted `Sigma_t1 / Sigma_t0` range; outside it the group keeps `Sigma_t0` (tally noise).
const SIG_T1_RATIO_RANGE: (f64, f64) = (0.5, 1.5);

// - structures section                                                               - //
/// Current-weighted `Sigma_t1` of one Atome region (Atome group order).
#[derive(Clone, Debug)]
pub(crate) struct RegionSigT1 {
    /// `sum_b s_b T_1m,b / sum_b s_b J_1m,b` `[1/cm]`, `s_b` the sign of bin `b`'s energy-integrated
    /// current (`NaN` where `sum s J <= 0`).
    pub sig_t1: Vec<f64>,
    /// `Y00` total / flux over the same mesh: equals the flux-weighted `Sigma_t` of tally 5
    /// (self-check of the bin layout).
    pub sig_t0: Vec<f64>,
    /// Coherence `sum_b s_b J_1m,b / sum_b |J_1m,b|` (1 = every bin's group current along `s_b`).
    pub coherence: Vec<f64>,
    /// `sig_t1` from the axial component ([`ACC_SH_AXIAL`]) alone. Diagnostic only; the transport
    /// data use [`Self::sig_t1`].
    pub sig_t1_axial: Vec<f64>,
    /// `sig_t1` from the two radial components alone (diagnostic).
    pub sig_t1_radial: Vec<f64>,
    /// Radial part of `sum s J`: `sum_radial s J / sum_all s J` (diagnostic; can leave `[0, 1]`
    /// where a radial group current runs against its bin's energy-integrated current).
    pub radial_share: Vec<f64>,
}

impl RegionSigT1 {
    // functions
    /// `Sigma_t1 / Sigma_t0` of group `g` when its current is resolved (coherence at least
    /// [`SIG_T1_MIN_COHERENCE`]) and the ratio is inside [`SIG_T1_RATIO_RANGE`]. Callers scale the
    /// cell's own `Sigma_t` by it, so a group that kept bundle data stays self-consistent.
    pub(super) fn usable(&self, g: usize) -> Option<f64> {
        let (t1, t0, coh) = (self.sig_t1[g], self.sig_t0[g], self.coherence[g]);
        let q = t1 / t0;
        let ok = t1.is_finite()
            && t0 > 0.0
            && coh >= SIG_T1_MIN_COHERENCE
            && (SIG_T1_RATIO_RANGE.0..=SIG_T1_RATIO_RANGE.1).contains(&q);
        ok.then_some(q)
    }
}

// - functions section                                                                - //
/// Current-weighted `Sigma_t1` per Atome region from [`ACC_TALLY_CURRENT`] (material x
/// cylindrical mesh x energy x `Y_lm`, `l <= 1`, scores `flux total`, track-length). Each mesh bin
/// and `l = 1` component gives `J = int psi Y_1m` and `T = int Sigma_t psi Y_1m` per group. The bin's
/// weight is the sign `s` of its energy-integrated current `J_tot` (bins with `|J_tot| <= 3 sigma`,
/// current nulls, are skipped), fixed before any per-group value is looked at, so
/// `Sigma_t1 = sum s T / sum s J` is a ratio of linear sums: no `J^2` noise bias and no selection
/// on noisy per-group bins (in multigroup data `T = Sigma_t J` track by track and the ratio is
/// exactly `Sigma_t`). Materials sharing a region are merged.
///
/// # Errors
/// Returns `Err` if the tally does not have 11 materials x mesh x `ng` x 4 bins and 2 scores.
pub(crate) fn current_weighted_sig_t1(
    cur: &OpenMcTally,
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<BTreeMap<usize, RegionSigT1>, String> {
    let n_mat = HOM_MATERIAL_REGIONS.len();
    let per_mesh_bin = n_mat * ng * ACC_SH_BINS;
    if cur.n_scores != 2 || cur.n_bins == 0 || !cur.n_bins.is_multiple_of(per_mesh_bin) {
        return Err(format!(
            "tally {ACC_TALLY_CURRENT}: {} bins x {} scores, expected a multiple of {per_mesh_bin} x 2 \
             ({n_mat} materials x mesh x {ng} groups x {ACC_SH_BINS} Y_lm; scores flux total)",
            cur.n_bins, cur.n_scores
        ));
    }
    let n_mesh = cur.n_bins / per_mesh_bin;
    let bin = |m: usize, cell: usize, e: usize, sh: usize| {
        ((m * n_mesh + cell) * ng + e) * ACC_SH_BINS + sh
    };
    // [region] -> (sum s T, sum s J, sum |J|, Y00 total, Y00 flux, axial sum s T, axial sum s J)
    // per Atome group.
    let mut acc: BTreeMap<usize, [Vec<f64>; 7]> = BTreeMap::new();
    for (m, name) in HOM_MATERIAL_REGIONS.iter().enumerate() {
        let r = lut_index_by_name(lut, name)
            .ok_or_else(|| format!("no Atome region for material '{name}'"))?;
        let a = acc
            .entry(r)
            .or_insert_with(|| std::array::from_fn(|_| vec![0.0; ng]));
        for cell in 0..n_mesh {
            for e in 0..ng {
                a[4][ng - 1 - e] += cur.mean(bin(m, cell, e, 0), 0);
                a[3][ng - 1 - e] += cur.mean(bin(m, cell, e, 0), 1);
            }
            for sh in 1..ACC_SH_BINS {
                let j_tot: f64 = (0..ng).map(|e| cur.mean(bin(m, cell, e, sh), 0)).sum();
                let var_tot: f64 = (0..ng)
                    .map(|e| cur.std(bin(m, cell, e, sh), 0).powi(2))
                    .sum();
                if j_tot == 0.0 || j_tot.abs() <= SIG_T1_MIN_J_SIGMAS * var_tot.sqrt() {
                    continue;
                }
                let s = j_tot.signum();
                for e in 0..ng {
                    let (g, b) = (ng - 1 - e, bin(m, cell, e, sh));
                    let (j, t) = (cur.mean(b, 0), cur.mean(b, 1));
                    a[0][g] += s * t;
                    a[1][g] += s * j;
                    a[2][g] += j.abs();
                    if sh == ACC_SH_AXIAL {
                        a[5][g] += s * t;
                        a[6][g] += s * j;
                    }
                }
            }
        }
    }
    let ratio = |num: f64, den: f64| if den > 0.0 { num / den } else { f64::NAN };
    Ok(acc
        .into_iter()
        .map(|(r, [st, sj, jall, t00, f00, st_ax, sj_ax])| {
            let v = RegionSigT1 {
                sig_t1: (0..ng).map(|g| ratio(st[g], sj[g])).collect(),
                sig_t0: (0..ng).map(|g| ratio(t00[g], f00[g])).collect(),
                coherence: (0..ng)
                    .map(|g| if jall[g] > 0.0 { sj[g] / jall[g] } else { 0.0 })
                    .collect(),
                sig_t1_axial: (0..ng).map(|g| ratio(st_ax[g], sj_ax[g])).collect(),
                sig_t1_radial: (0..ng)
                    .map(|g| ratio(st[g] - st_ax[g], sj[g] - sj_ax[g]))
                    .collect(),
                radial_share: (0..ng)
                    .map(|g| {
                        if sj[g] > 0.0 {
                            (sj[g] - sj_ax[g]) / sj[g]
                        } else {
                            f64::NAN
                        }
                    })
                    .collect(),
            };
            (r, v)
        })
        .collect())
}

/// Copy of `xs` (CE-substituted) with the current-weighted `Sigma_t1` in the transport data of
/// every cell of a CE region: `Sigma_tr = Sigma_t1 - s1_out`, `Sigma_t2 = Sigma_t1 - s2_gg`,
/// `D2 = 9 / (35 (Sigma_t1 - s3_gg))` (extended transport: `Sigma_t1` in every `l >= 1` moment;
/// same `5 %` floor as [`substitute_ce_xs`]). Used by `NEM` `SP3` and the `P0` `S_N` run.
/// `CurrentL1` keeps `Sigma_t0` in `Sigma_t2` / `D2` (consistent `P1`: only `Sigma_tr` / `D0`
/// change). `CurrentS1` also scales `s1_out` by `q = Sigma_t1 / Sigma_t0`.
pub(super) fn apply_sig_t1_ce(
    xs: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    sig_t1: &BTreeMap<usize, RegionSigT1>,
    mode: SigT1Mode,
) -> MacroXsField {
    let ng = xs.n_groups;
    let l1_only = mode == SigT1Mode::CurrentL1;
    let scale_s1 = mode == SigT1Mode::CurrentS1;
    let mut out =
        MacroXsField::with_capacity(xs.n_states(), xs.n_cells, ng, xs.delayed_groups);
    let mut state_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        let old_s = xs.state_of_cell(c);
        let pair = ce.get(&r).zip(sig_t1.get(&r));
        let key = (old_s, if pair.is_some() { r } else { usize::MAX });
        if let Some(&new_s) = state_map.get(&key) {
            let _ = out.push_cell_state(new_s);
            continue;
        }
        let mut st = xs.extract_state(old_s);
        if let Some((rx, t1)) = pair {
            for g in 0..ng {
                let Some(q) = t1.usable(g).filter(|_| ce_group_ok(rx, g)) else {
                    continue;
                };
                let st1 = st.sig_t[g] * q;
                let min_tr = 0.05 * st1;
                let pos_or = |v: f64| if v >= min_tr { v } else { st1 };
                let s1 = if scale_s1 {
                    rx.s1_out[g] * q
                } else {
                    rx.s1_out[g]
                };
                let tr = pos_or(st1 - s1);
                st.sig_tr[g] = tr;
                st.d0[g] = 1.0 / (3.0 * tr);
                if !l1_only {
                    let t3 = pos_or(st1 - rx.s3_diag[g]);
                    st.sig_t2[g] = pos_or(st1 - rx.s2_diag[g]);
                    st.d2[g] = 9.0 / (35.0 * t3);
                }
            }
        }
        if let Ok(new_s) = out.push_state_and_cell(&st) {
            state_map.insert(key, new_s);
        }
    }
    out
}

/// Per-region `Sigma_t1 / Sigma_t0` table of [`current_weighted_sig_t1`]: the `Y00` self-check
/// against tally 5's `Sigma_t`, the flux-weighted mean change and every group's ratio
/// (`--` = unresolved, keeps `Sigma_t0`).
pub(super) fn format_sig_t1_report(
    lut: SpxRegionIndices,
    t1: &BTreeMap<usize, RegionSigT1>,
    ce: &BTreeMap<usize, RegionCeXs>,
) -> String {
    let mut s = String::from(
        "\n=== Sigma_t1 (current-weighted, tally 9) / Sigma_t0 (flux-weighted) per region ===\n",
    );
    for (r, t) in t1 {
        let Some(rx) = ce.get(r) else { continue };
        let ng = rx.sig_t.len();
        let mut worst_y00 = 0.0_f64;
        let (mut num, mut den, mut used) = (0.0, 0.0, 0_usize);
        let mut row = String::new();
        for g in 0..ng {
            if rx.sig_t[g] > 0.0 && t.sig_t0[g].is_finite() && ce_group_ok(rx, g) {
                worst_y00 = worst_y00.max((t.sig_t0[g] / rx.sig_t[g] - 1.0).abs());
            }
            match t.usable(g) {
                Some(q) => {
                    num += rx.flux[g] * (q - 1.0);
                    den += rx.flux[g];
                    used += 1;
                    let _ = write!(row, " {q:.3}");
                }
                None => row.push_str("    --"),
            }
        }
        let mean = if den > 0.0 { 100.0 * num / den } else { 0.0 };
        let _ = writeln!(
            s,
            "  {:14} Y00 vs tally-5 Sigma_t max |rel diff| {worst_y00:.1e} | {used}/{ng} groups | \
             flux-weighted (Sigma_t1/Sigma_t0 - 1) {mean:+.2} %\n    {row}",
            region_display_name(lut, *r)
        );
        let _ = write!(s, "{}", format_sig_t1_split(t, rx));
    }
    s
}

/// Axial / radial split of one region's [`RegionSigT1`] over its resolved groups: the flux-weighted
/// `Sigma_t1 / Sigma_t0 - 1` of each component alone, the flux-weighted radial share of `sum s J`,
/// and each group's axial and radial ratio (`--` = unresolved or no current of that component).
/// A component whose ratio moves between core loadings while the other stays put localizes a
/// loading-dependent current spectrum.
fn format_sig_t1_split(t: &RegionSigT1, rx: &RegionCeXs) -> String {
    let ng = rx.sig_t.len();
    let (mut ax, mut rad, mut share) = ([0.0_f64; 2], [0.0_f64; 2], [0.0_f64; 2]);
    let (mut ax_row, mut rad_row) = (String::new(), String::new());
    let add = |acc: &mut [f64; 2], row: &mut String, q: f64, w: f64| {
        if q.is_finite() {
            acc[0] += w * (q - 1.0);
            acc[1] += w;
            let _ = write!(row, " {q:.3}");
        } else {
            row.push_str("    --");
        }
    };
    for g in 0..ng {
        if t.usable(g).is_none() {
            ax_row.push_str("    --");
            rad_row.push_str("    --");
            continue;
        }
        let w = rx.flux[g];
        add(&mut ax, &mut ax_row, t.sig_t1_axial[g] / t.sig_t0[g], w);
        add(&mut rad, &mut rad_row, t.sig_t1_radial[g] / t.sig_t0[g], w);
        if t.radial_share[g].is_finite() {
            share[0] += w * t.radial_share[g];
            share[1] += w;
        }
    }
    let pct = |a: [f64; 2]| {
        if a[1] > 0.0 {
            100.0 * a[0] / a[1]
        } else {
            f64::NAN
        }
    };
    let frac = |a: [f64; 2]| if a[1] > 0.0 { a[0] / a[1] } else { f64::NAN };
    format!(
        "    axial-only {:+.2} % | radial-only {:+.2} % | radial share of sum s J {:.3}\n  ax{ax_row}\n rad{rad_row}\n",
        pct(ax),
        pct(rad),
        frac(share)
    )
}

/// Copy of `xs` with `Sigma_tr = Sigma_t1 - s1_out` (and `D0`) recomputed from `aniso`'s `P1`
/// tables, so the `S_N` consistent-`Sigma_t1` term `Sigma_t - (Sigma_tr + s1_out)` is exactly
/// `Sigma_t - Sigma_t1`: zero with `sig_t1 = None` (flux-weighted), the current-weighted correction
/// otherwise (`sig_t1 = (cell regions, per-region Sigma_t1)`; unresolved groups keep `Sigma_t`).
pub(super) fn with_consistent_sig_tr(
    xs: &MacroXsField,
    aniso: &SnAnisoScatter,
    sig_t1: Option<(&[usize], &BTreeMap<usize, RegionSigT1>)>,
) -> MacroXsField {
    let ng = xs.n_groups;
    let mut out =
        MacroXsField::with_capacity(xs.n_states(), xs.n_cells, ng, xs.delayed_groups);
    let mut state_map: BTreeMap<(usize, u32, usize), u32> = BTreeMap::new();
    for (c, &mid) in aniso.cell_mat.iter().enumerate() {
        let old_s = xs.state_of_cell(c);
        let r_key = sig_t1
            .and_then(|(regs, _)| regs.get(c).copied())
            .unwrap_or(usize::MAX);
        let key = (old_s, mid, r_key);
        if let Some(&new_s) = state_map.get(&key) {
            let _ = out.push_cell_state(new_s);
            continue;
        }
        let mut st = xs.extract_state(old_s);
        let tabs = &aniso.mats[u32_to_usize(mid)];
        if let Some(s1) = tabs.get(1) {
            let t1 = sig_t1.and_then(|(regs, m)| regs.get(c).and_then(|r| m.get(r)));
            for g in 0..ng {
                let s1_out: f64 = (0..ng).map(|dst| s1[dst * ng + g]).sum();
                let st1 = st.sig_t[g] * t1.and_then(|t| t.usable(g)).unwrap_or(1.0);
                let tr = st1 - s1_out;
                if tr > 0.0 {
                    st.sig_tr[g] = tr;
                    st.d0[g] = 1.0 / (3.0 * tr);
                }
            }
        }
        if let Ok(new_s) = out.push_state_and_cell(&st) {
            state_map.insert(key, new_s);
        }
    }
    out
}

/// Scales the `l >= 1` moments of every `(g_in, g_out)` entry of `tables` (`[l][dst * ng + src]`)
/// by the largest `alpha in [0, 1]` keeping `f(mu) = 1/2 + alpha * sum_{l>=1} (2l+1)/2 (a_l/a_0) P_l(mu)`
/// non-negative on a 401-point `mu` grid (entries with `a_0 <= 0` lose their higher moments): the
/// fixup `OpenMC` MG needs to sample Legendre scattering. `f` is affine in `alpha`, so
/// `alpha = min(1, 1/2 / -min_mu g(mu))` in closed form. Returns `(entries changed, P0 weight fraction)`.
pub(super) fn fix_legendre_nonnegative(
    tables: &mut [Vec<f64>],
    ng: usize,
) -> (usize, f64) {
    const N_MU: usize = 401;
    let l_max = tables.len().saturating_sub(1);
    if l_max == 0 {
        return (0, 0.0);
    }
    let mus: Vec<f64> = (0..N_MU)
        .map(|k| -1.0 + 2.0 * usize_to_f64(k) / usize_to_f64(N_MU - 1))
        .collect();
    let mut p: Vec<Vec<f64>> = vec![vec![1.0; N_MU], mus.clone()];
    for l in 2..=l_max {
        let lf = usize_to_f64(l);
        let next = mus
            .iter()
            .zip(&p[l - 1])
            .zip(&p[l - 2])
            .map(|((&mu, &p1), &p2)| ((2.0 * lf - 1.0) * mu * p1 - (lf - 1.0) * p2) / lf)
            .collect();
        p.push(next);
    }
    let (mut n_fixed, mut w_fixed, mut w_total) = (0_usize, 0.0_f64, 0.0_f64);
    for idx in 0..ng * ng {
        let a0 = tables[0][idx];
        if a0 <= 0.0 {
            if (1..=l_max).any(|l| tables[l][idx] != 0.0) {
                n_fixed += 1;
            }
            for t in tables.iter_mut().skip(1) {
                t[idx] = 0.0;
            }
            continue;
        }
        w_total += a0;
        let w: Vec<f64> = (1..=l_max)
            .map(|l| 0.5 * usize_to_f64(2 * l + 1) * tables[l][idx] / a0)
            .collect();
        let g_min = (0..N_MU)
            .map(|k| {
                w.iter()
                    .zip(&p[1..])
                    .map(|(wl, pl)| wl * pl[k])
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        if 0.5 + g_min < 0.0 {
            let alpha = (0.5 / -g_min).min(1.0);
            for t in tables.iter_mut().skip(1) {
                t[idx] *= alpha;
            }
            n_fixed += 1;
            w_fixed += a0;
        }
    }
    (
        n_fixed,
        if w_total > 0.0 {
            w_fixed / w_total
        } else {
            0.0
        },
    )
}

/// Builds `S_N` anisotropic scattering tables from condensed `CE` tallies, falling back to
/// `bundle_aniso` in empty/unresolved groups and applying `aniso_part`, `CurrentS1`,
/// optional non-negative Legendre fixup, and `CurrentL1` within-group removal shifts.
#[allow(
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    reason = "CE table assembly: geometry, data, bundle fallback and three independent diagnostic switches"
)]
pub(super) fn build_ce_aniso_scatter(
    cell_regions: &[usize],
    xs_ce: &MacroXsField,
    ce: &BTreeMap<usize, RegionCeXs>,
    bundle_aniso: &SnAnisoScatter,
    l_max: usize,
    legendre_fixup: bool,
    aniso_part: AnisoPart,
    sig_t1: Option<&BTreeMap<usize, RegionSigT1>>,
    sig_t1_mode: SigT1Mode,
) -> Result<SnAnisoScatter, String> {
    let ng = xs_ce.n_groups;
    let mut reg_map: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        if reg_map.contains_key(&r) {
            continue;
        }
        let s0 = csr_to_dense(xs_ce.sig_s0_cell(c), ng);
        let mut tables = vec![s0];
        let mat_id = usize::try_from(bundle_aniso.cell_mat[c]).unwrap_or(0);
        for (l, b_mat) in bundle_aniso.mats[mat_id]
            .iter()
            .enumerate()
            .take(l_max + 1)
            .skip(1)
        {
            let mut tbl = if let Some(rx) = ce.get(&r) {
                match l {
                    1 => rx.s1.clone(),
                    2 => rx.s2.clone(),
                    3 => rx.s3.clone(),
                    _ => vec![0.0_f64; ng * ng],
                }
            } else {
                b_mat.clone()
            };
            if let Some(rx) = ce.get(&r) {
                for src in 0..ng {
                    if !ce_group_ok(rx, src) {
                        for dst in 0..ng {
                            tbl[dst * ng + src] = b_mat[dst * ng + src];
                        }
                    }
                }
            }
            tables.push(tbl);
        }
        if aniso_part != AnisoPart::All {
            for t in tables.iter_mut().skip(1) {
                for dst in 0..ng {
                    for src in 0..ng {
                        if (dst == src) != (aniso_part == AnisoPart::Diag) {
                            t[dst * ng + src] = 0.0;
                        }
                    }
                }
            }
        }
        // Scale CE P1 columns by `q = Sigma_t1 / Sigma_t0` before any Legendre fixup so the
        // angular distribution itself reflects current-weighted P1 scattering.
        if sig_t1_mode == SigT1Mode::CurrentS1
            && let (Some(t1map), Some(rx), Some(p1)) =
                (sig_t1, ce.get(&r), tables.get_mut(1))
            && let Some(t1) = t1map.get(&r)
        {
            for src in 0..ng {
                if let Some(q) = t1.usable(src).filter(|_| ce_group_ok(rx, src)) {
                    for dst in 0..ng {
                        p1[dst * ng + src] *= q;
                    }
                }
            }
        }
        if legendre_fixup {
            let (n_fixed, w_frac) = fix_legendre_nonnegative(&mut tables, ng);
            println!(
                "  [legendre-fixup] region {r}: {n_fixed} (g_in, g_out) entries scaled (P0 weight {w_frac:.2e})"
            );
        }
        // Consistent-P1 current-weighted Sigma_t1: (Sigma_t0 - Sigma_t1) added to the within-group
        // P1 entry turns the l = 1 removal Sigma_t0 - s1_gg into Sigma_t1 - s1_gg and leaves l != 1
        // untouched (applied after any fixup: it is a removal term, not an angular distribution).
        if sig_t1_mode == SigT1Mode::CurrentL1
            && let (Some(t1map), Some(rx), Some(p1)) =
                (sig_t1, ce.get(&r), tables.get_mut(1))
            && let Some(t1) = t1map.get(&r)
        {
            for g in 0..ng {
                if let Some(q) = t1.usable(g).filter(|_| ce_group_ok(rx, g)) {
                    p1[g * ng + g] += xs_ce.sig_t(c, g) * (1.0 - q);
                }
            }
        }
        reg_map.insert(r, tables);
    }
    SnAnisoScatter::from_region_tables(cell_regions, &reg_map, ng, l_max)
        .map_err(|e| format!("CE SnAnisoScatter: {e:?}"))
}

/// `P0` scattering entry `src -> dst` of a per-cell CSR (rows = destination groups).
pub(super) fn scatter_entry(m: &CsrMatrixF64, dst: usize, src: usize) -> f64 {
    let (Some(&s), Some(&e)) = (m.indptr.get(dst), m.indptr.get(dst + 1)) else {
        return 0.0;
    };
    let (s, e) = (
        usize::try_from(s).unwrap_or(0),
        usize::try_from(e).unwrap_or(0),
    );
    m.indices[s..e]
        .iter()
        .zip(&m.values[s..e])
        .find(|&(&c, _)| usize::try_from(c).is_ok_and(|c| c == src))
        .map_or(0.0, |(_, &v)| v)
}
