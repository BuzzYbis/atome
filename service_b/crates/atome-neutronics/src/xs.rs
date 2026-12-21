// SPDX-License-Identifier: MIT

//! Pure Bondarenko self-shielding, `(sqrt(T), ln(sigma0))` interpolation, and isotopic
//! macroscopic condensation (`ATOME-SPEC-01` Ch. 3 & `ATOME-SPEC-02` Sec. 6.4.1).
//!
//! ## Bundle Reaction-Slot Contract (`Manifest::rx_names` & `Manifest::rx_ss_names`)
//!
//! Service A and Service B lock the exact semantics of every reaction slot (`CR-X01`):
//! - `total`: MT1 total cross section (`sigma_t`).
//! - `capture`: **MT102 `(n,gamma)` radiative capture ONLY** (MUST NOT include MT103 `(n,p)` or
//!   MT107 `(n,alpha)`, which occupy their own dedicated slots).
//! - `fission`: MT18 total fission cross section (`sigma_f`).
//! - `n2n`: MT16 `(n,2n)` neutron-production reaction.
//! - `np`: MT103 `(n,p)` charged-particle disappearance reaction.
//! - `nalpha`: MT107 `(n,alpha)` charged-particle disappearance reaction.
//! - `absorption`: total disappearance absorption
//!   `sigma_a = sigma_capture(MT102) + sigma_fission(MT18) + sigma_np(MT103) + sigma_nalpha(MT107)`.
//!   Service B reconstructs self-shielded `sigma_a` from `f_c * capture + f_f * fission + np + nalpha`
//!   so `(n,p)` and `(n,alpha)` are counted **exactly once**.
//! - `nu_fission`: total neutron production `nu * sigma_f`.
//! - `dest`: destruction cross section `sigma_a + sigma_n2n`.
//! - `rx_ss_names`: `total` (MT1), `capture` (MT102 ONLY), `fission` (MT18), `elastic` (MT2),
//!   and `p1_transport` (P1 out-scatter / transport).

use crate::NeutronicsError;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use atome_data::{
    CsrMatrixF64, MacroXsField, MacroXsState, NuclearDataBundle, NuclideData,
};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use rayon::prelude::*;

// - constants section                                                                - //

/// Barn-to-cm^2 conversion factor (`1e-24 cm^2 / b`).
const BARN_TO_CM2: f64 = 1.0e-24;
/// Density unit `atom/(b*cm)` times `barn` already yields `cm^-1` directly (`1e24 * 1e-24 = 1`).
const _: () = assert!((BARN_TO_CM2 * 1.0e24 - 1.0).abs() < 1.0e-12);

// - functions section                                                                - //

/// Computes Fritsch-Carlson PCHIP slopes `d[0..n]` in-place without per-lookup allocations.
fn compute_pchip_slopes(
    xs: &[f64],
    h: &[f64],
    ys: &[f64],
    delta: &mut [f64],
    d: &mut [f64],
) {
    let n = xs.len();
    debug_assert!(
        n >= 2
            && ys.len() == n
            && h.len() == n - 1
            && delta.len() == n - 1
            && d.len() == n
    );
    if n == 2 {
        let slope = (ys[1] - ys[0]) / h[0];
        d[0] = slope;
        d[1] = slope;
        return;
    }
    for k in 0..(n - 1) {
        delta[k] = (ys[k + 1] - ys[k]) / h[k];
    }
    d[0] = 0.0;
    d[n - 1] = 0.0;
    for k in 1..(n - 1) {
        if delta[k - 1] * delta[k] > 0.0 {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        } else {
            d[k] = 0.0;
        }
    }

    let d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
    d[0] = if d0 * delta[0] <= 0.0 {
        0.0
    } else if delta[0] * delta[1] <= 0.0 && d0.abs() > 3.0 * delta[0].abs() {
        3.0 * delta[0]
    } else {
        d0
    };

    let dn = ((2.0 * h[n - 2] + h[n - 3]) * delta[n - 2] - h[n - 2] * delta[n - 3])
        / (h[n - 2] + h[n - 3]);
    d[n - 1] = if dn * delta[n - 2] <= 0.0 {
        0.0
    } else if delta[n - 2] * delta[n - 3] <= 0.0 && dn.abs() > 3.0 * delta[n - 2].abs() {
        3.0 * delta[n - 2]
    } else {
        dn
    };
}

// - constants section                                                                - //

/// Number of independent shards in [`BondarenkoXsProvider::sigma0_cache`] to avoid write-lock
/// contention across parallel Rayon threads packing thousands of cells.
const SIGMA0_CACHE_SHARDS: usize = 64;
/// Maximum entries per shard before clearing (`64 * 1024 = 65_536` total).
const SIGMA0_SHARD_MAX_ENTRIES: usize = 1_024;

// - structures section                                                               - //

/// Static per-nuclide scatter tables precomputed once in [`BondarenkoXsProvider::new`].
///
/// Eliminates repeated `O(G^3)` row-scanning of `scatter_l[0]` and `scatter_l[1]` inside every
/// cell/group evaluation while preserving bit-exact ascending-`dst` summation order.
#[derive(Clone)]
struct PrecomputedNuclideScatter {
    /// Column-major off-diagonal `P0` scatter offsets `[ng + 1]`.
    s0_col_offsets: Vec<usize>,
    /// Ascending destination group indices for off-diagonal `P0` entries.
    s0_col_dst: Vec<usize>,
    /// Off-diagonal `P0` infinite-dilution scatter values `[b]`.
    s0_col_val: Vec<f64>,
    /// Infinite-dilution `P1` out-scattering sum `sum_dst scatter_l[1][dst, g]` (`[ng]`).
    s1_out_inf: Vec<f64>,
    /// Diagonal `P2` scatter entries `scatter_l[2][g, g]` (`[ng]`).
    s2_diag: Vec<f64>,
    /// Diagonal `P3` scatter entries `scatter_l[3][g, g]` (`[ng]`).
    s3_diag: Vec<f64>,
}

impl PrecomputedNuclideScatter {
    // constructors
    /// Transposes `P0` off-diagonal scatter to column-major CSR by source group and extracts
    /// `P1` column sums plus `P2`/`P3` diagonal entries for one nuclide.
    fn from_nuclide(nuc: &NuclideData, ng: usize) -> Self {
        let mut s0_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ng];
        if let Some(s0_mat) = nuc.scatter_l.first() {
            for dst in 0..ng {
                let (start, end) = csr_row_range(&s0_mat.indptr, dst);
                for idx in start..end {
                    let src = u32_to_usize(s0_mat.indices[idx]);
                    if src < ng && src != dst {
                        s0_cols[src].push((dst, s0_mat.values[idx]));
                    }
                }
            }
        }
        let nnz_off: usize = s0_cols.iter().map(Vec::len).sum();
        let mut s0_col_offsets = Vec::with_capacity(ng + 1);
        let mut s0_col_dst = Vec::with_capacity(nnz_off);
        let mut s0_col_val = Vec::with_capacity(nnz_off);
        for col in &s0_cols {
            s0_col_offsets.push(s0_col_dst.len());
            for &(dst, val) in col {
                s0_col_dst.push(dst);
                s0_col_val.push(val);
            }
        }
        s0_col_offsets.push(s0_col_dst.len());

        let mut s1_out_inf = vec![0.0_f64; ng];
        if let Some(s1_mat) = nuc.scatter_l.get(1) {
            for dst in 0..ng {
                let (start, end) = csr_row_range(&s1_mat.indptr, dst);
                for idx in start..end {
                    let src = u32_to_usize(s1_mat.indices[idx]);
                    if src < ng {
                        s1_out_inf[src] += s1_mat.values[idx];
                    }
                }
            }
        }
        let s2_diag = (0..ng)
            .map(|g| nuc.scatter_l.get(2).map_or(0.0, |m| m.diag_entry(g)))
            .collect();
        let s3_diag = (0..ng)
            .map(|g| nuc.scatter_l.get(3).map_or(0.0, |m| m.diag_entry(g)))
            .collect();

        Self {
            s0_col_offsets,
            s0_col_dst,
            s0_col_val,
            s1_out_inf,
            s2_diag,
            s3_diag,
        }
    }
}

/// Exact bit-level key for bit-identical Bondarenko `sigma0` memoization across cells,
/// depletion substeps, and macro/micro XS evaluations (`toward-m10.md` Decision 3 & Phase D).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Sigma0CellKey {
    region_idx: usize,
    zais: Vec<u32>,
    dens_bits: Vec<u64>,
    temps_bits: Vec<u64>,
    sigma_e_bits: Option<Vec<u64>>,
}

impl Sigma0CellKey {
    // constructors
    /// Captures exact `f64::to_bits` representations of densities, temperatures, and optional
    /// escape cross-section override for bit-identical memo lookup.
    fn new(
        region_idx: usize,
        zais: &[u32],
        densities: &[f64],
        temps: &[f64],
        sigma_e_override: Option<&[f64]>,
    ) -> Self {
        Self {
            region_idx,
            zais: zais.to_vec(),
            dens_bits: densities.iter().map(|&v| v.to_bits()).collect(),
            temps_bits: temps.iter().map(|&v| v.to_bits()).collect(),
            sigma_e_bits: sigma_e_override
                .map(|s| s.iter().map(|&v| v.to_bits()).collect()),
        }
    }

    // functions
    /// Hashes `region_idx`, temperatures, and densities into a shard index in `0..SIGMA0_CACHE_SHARDS`.
    #[inline]
    fn shard_index(&self) -> usize {
        let mut h = u64::try_from(self.region_idx)
            .unwrap_or(0)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &b in &self.temps_bits {
            h ^= b.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = h.rotate_left(27);
        }
        for &b in &self.dens_bits {
            h ^= b.wrapping_mul(0x94d0_49bb_1331_11eb);
            h = h.rotate_left(31);
        }
        let mask = u64::try_from(SIGMA0_CACHE_SHARDS - 1).unwrap_or(0);
        usize::try_from(h & mask).unwrap_or(0)
    }
}

/// Pure Bondarenko self-shielding and macroscopic XS provider with precomputed PCHIP slopes,
/// precomputed column-major scatter tables, and sharded bit-exact cell `sigma0` memoization.
pub struct BondarenkoXsProvider<'a> {
    bundle: &'a NuclearDataBundle,
    zai_to_idx: HashMap<u32, usize>,
    /// Precomputed `ln(sigma0)` PCHIP slopes, indexed as
    /// `((((nuc_idx * n_rx_ss + rx_ss_idx) * n_t + it) * n_s0 + is) * ng) + g`.
    pchip_derivs: Vec<f64>,
    /// Precomputed per-nuclide column-major `P0` and `P1`/`P2`/`P3` scatter tables.
    nuc_scatter: Vec<PrecomputedNuclideScatter>,
    /// Optional per-region PCHIP slopes and scatter tables matching `bundle.nuclides_for_region`.
    region_tables: Vec<Option<(Vec<f64>, Vec<PrecomputedNuclideScatter>)>>,
    /// Sharded bit-exact memo cache mapping `(region, zais, dens_bits, temps_bits, sigma_e_bits)`
    /// to converged flat `[ng * n_mix]` background cross sections `sigma0[g * n_mix + k]`.
    sigma0_cache: Vec<RwLock<HashMap<Sigma0CellKey, Vec<f64>>>>,
    /// Cached reaction-slot indices resolved once from `bundle.manifest()`.
    macro_rx_indices: Option<MacroRxIndices>,
    /// `true` when `bundle.manifest().nuclide_zais` has unique entries matching every nuclide
    /// table's exact order (`O(1)` direct indexing in place of duplicate scan + `HashMap` lookup).
    bundle_zais_unique: bool,
    /// When `false`, skips `sigma0_cache` key allocation/lookup (for callers that already
    /// deduplicated bit-identical cell states across continuous TH fields).
    use_sigma0_cache: bool,
    /// When `true` and `flux_weight` is `None`, condenses mixture `chi`, `chi_p`, `chi_d`, and
    /// `beta_i` using the cell's local 0D infinite-medium slowing-down spectrum instead of flat
    /// unit group weights (preventing thermal-group `sigma_f` peaks from drowning out fast
    /// `U-238` fission in multigroup fast-reactor mixtures).
    use_0d_fission_spectrum: bool,
}

// - functions section                                                                - //

/// Validates matching non-empty lengths, unique `ZAI` entries, non-negative densities
/// `[atom/(b*cm)]`, and strictly positive temperatures `[K]`.
fn validate_mixture_inputs(
    zais: &[u32],
    densities_atom_per_b_cm: &[f64],
    temps_k: &[f64],
) -> Result<(), NeutronicsError> {
    let n = zais.len();
    if n == 0 || densities_atom_per_b_cm.len() != n || temps_k.len() != n {
        return Err(NeutronicsError::InvalidInput(
            "nuclide, density, and temperature slices must match and be non-empty"
                .to_string(),
        ));
    }
    // Mixtures are a handful of nuclides: a quadratic scan avoids hashing and allocation.
    let mut seen = if n > 32 {
        Some(HashSet::with_capacity(n))
    } else {
        None
    };
    for (k, &z) in zais.iter().enumerate() {
        let dup = match seen.as_mut() {
            Some(set) => !set.insert(z),
            None => zais[..k].contains(&z),
        };
        if dup {
            return Err(NeutronicsError::InvalidInput(format!(
                "duplicate nuclide ZAI {z} in mixture"
            )));
        }
        let d = densities_atom_per_b_cm[k];
        let t = temps_k[k];
        if !d.is_finite() || d < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "nuclide {z} has invalid density {d} (must be finite and >= 0)"
            )));
        }
        if !t.is_finite() || t <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "nuclide {z} has invalid temperature {t} K (must be finite and > 0)"
            )));
        }
    }
    Ok(())
}

// - structures section                                                               - //

/// Temperature half of a Bondarenko f-factor stencil: `sqrt(T)` bracket and weight.
#[derive(Clone, Copy)]
struct TStencil {
    it0: usize,
    it1: usize,
    wt: f64,
}

// - enumerations section                                                             - //

/// Precomputed 1D `ln(sigma0)` PCHIP basis hoisted once per `(nuclide, group)` and reused
/// across all 5 self-shielded reactions and 2 temperature knots (bit-identical to `eval_pchip_1d_precomputed`).
#[derive(Clone, Copy)]
enum PchipBasis {
    ClampLow,
    ClampHigh,
    Linear2 {
        w: f64,
    },
    Cubic {
        h00: f64,
        h10_dx: f64,
        h01: f64,
        h11_dx: f64,
    },
}

impl PchipBasis {
    // constructors
    /// Builds the Hermite cubic (or clamp/linear-2 fallback) basis for `x` inside interval
    /// `[xs[i0], xs[i0 + 1]]`.
    #[inline]
    fn from_grid(xs: &[f64], i0: usize, x: f64) -> Self {
        let n = xs.len();
        debug_assert!(n >= 2 && i0 + 1 < n);
        if x <= xs[0] {
            return Self::ClampLow;
        }
        if x >= xs[n - 1] {
            return Self::ClampHigh;
        }
        if n == 2 {
            let w = ((x - xs[0]) / (xs[1] - xs[0])).clamp(0.0, 1.0);
            return Self::Linear2 { w };
        }
        let dx = xs[i0 + 1] - xs[i0];
        let t = ((x - xs[i0]) / dx).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        Self::Cubic {
            h00,
            h10_dx: h10 * dx,
            h01,
            h11_dx: h11 * dx,
        }
    }
}

// - structures section                                                               - //

/// `ln(sigma0)` half of a Bondarenko f-factor stencil with hoisted PCHIP basis.
#[derive(Clone, Copy)]
struct S0Stencil {
    is0: usize,
    basis: PchipBasis,
}

/// A mixture nuclide resolved once per cell: bundle data, scatter cache, PCHIP slope base,
/// and `sqrt(T)` stencil.
#[derive(Clone, Copy)]
struct MixNuc<'b> {
    nuc: &'b NuclideData,
    scat: &'b PrecomputedNuclideScatter,
    derivs: &'b [f64],
    base: usize,
    ts: TStencil,
}

/// Validates densities `[atom/(b*cm)]` and temperatures `[K]` when `zais` are already known
/// to be unique and ordered.
fn validate_mixture_dens_temps(
    zais: &[u32],
    densities_atom_per_b_cm: &[f64],
    temps_k: &[f64],
) -> Result<(), NeutronicsError> {
    let n = zais.len();
    if n == 0 || densities_atom_per_b_cm.len() != n || temps_k.len() != n {
        return Err(NeutronicsError::InvalidInput(
            "nuclide, density, and temperature slices must match and be non-empty"
                .to_string(),
        ));
    }
    for (k, &z) in zais.iter().enumerate() {
        let d = densities_atom_per_b_cm[k];
        let t = temps_k[k];
        if !d.is_finite() || d < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "nuclide {z} has invalid density {d} (must be finite and >= 0)"
            )));
        }
        if !t.is_finite() || t <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "nuclide {z} has invalid temperature {t} K (must be finite and > 0)"
            )));
        }
    }
    Ok(())
}

/// Checks whether `bundle.manifest().nuclide_zais` is duplicate-free and matches the exact order
/// of the global and every region-specific nuclide table.
fn bundle_zais_are_unique_and_ordered(bundle: &NuclearDataBundle) -> bool {
    let m = bundle.manifest();
    let zais = &m.nuclide_zais;
    let matches_order = |nucs: &[NuclideData]| {
        nucs.len() == zais.len() && zais.iter().zip(nucs).all(|(&z, nuc)| z == nuc.zai)
    };
    if !matches_order(bundle.nuclides()) {
        return false;
    }
    if bundle.has_region_nuclides()
        && !(0..m.region_ids.len()).all(|r| matches_order(bundle.nuclides_for_region(r)))
    {
        return false;
    }
    let mut seen = HashSet::with_capacity(zais.len());
    zais.iter().all(|&z| seen.insert(z))
}

/// Resolved `Manifest` reaction and self-shielding slot indices for macroscopic condensation.
#[derive(Clone, Copy)]
struct MacroRxIndices {
    rx: [usize; 7],
    n3n: Option<usize>,
    ss: [usize; 5],
}

/// Resolved `Manifest` reaction and self-shielding slot indices for microscopic shielding.
struct ShieldedRxIndices {
    a: usize,
    c: usize,
    f: usize,
    n2n: usize,
    n3n: Option<usize>,
    nnp: Option<usize>,
    np: usize,
    na: usize,
    dest: Option<usize>,
    ss_c: usize,
    ss_f: usize,
}

/// Mutable per-cell macroscopic cross-section and fission-spectrum accumulators.
struct MacroAccum<'a> {
    sig_t: &'a mut [f64],
    sig_a: &'a mut [f64],
    nu_sig_f: &'a mut [f64],
    kappa_p: &'a mut [f64],
    kappa_d: &'a mut [f64],
    nu_p_fiss_rate: &'a mut f64,
    total_nu_fiss_rate: &'a mut f64,
    chi_p: &'a mut [f64],
    nu_d_fiss_rate: &'a mut [f64],
    chi_d: &'a mut [f64],
    dense_s0: &'a mut [f64],
    raw_accs: [f64; 3],
}

impl<'a> BondarenkoXsProvider<'a> {
    // functions
    /// Precomputes `ln(sigma0)` `PCHIP` slopes and column-major scatter caches for every nuclide
    /// in one region table.
    fn precompute_nuclide_tables(
        m: &atome_data::Manifest,
        nuclides: &[NuclideData],
    ) -> (Vec<f64>, Vec<PrecomputedNuclideScatter>) {
        let ng = m.num_groups;
        let n_rx_ss = m.rx_ss_names.len();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();
        let n_nuc = nuclides.len();
        let per_nuc = n_rx_ss * n_t * n_s0 * ng;
        let mut pchip_derivs = vec![0.0_f64; n_nuc * per_nuc];

        if n_s0 >= 2 && n_rx_ss > 0 && n_t > 0 && ng > 0 {
            let xs = &m.ln_sigma0_grid_asc;
            let h: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
            let fill_one = |nuc: &NuclideData, out_derivs: &mut [f64]| {
                let mut ys = vec![0.0_f64; n_s0];
                let mut delta = vec![0.0_f64; n_s0 - 1];
                let mut d = vec![0.0_f64; n_s0];
                for rx in 0..n_rx_ss {
                    for it in 0..n_t {
                        for g in 0..ng {
                            for (is, y_slot) in ys.iter_mut().enumerate().take(n_s0) {
                                let local_idx =
                                    ((((rx * n_t) + it) * n_s0 + is) * ng) + g;
                                *y_slot = nuc.f_factors[local_idx];
                            }
                            compute_pchip_slopes(xs, &h, &ys, &mut delta, &mut d);
                            for (is, &d_val) in d.iter().enumerate().take(n_s0) {
                                let local_idx =
                                    ((((rx * n_t) + it) * n_s0 + is) * ng) + g;
                                out_derivs[local_idx] = d_val;
                            }
                        }
                    }
                }
            };
            if n_nuc >= 4 {
                pchip_derivs
                    .par_chunks_mut(per_nuc)
                    .zip(nuclides.par_iter())
                    .for_each(|(out, nuc)| fill_one(nuc, out));
            } else {
                for (out, nuc) in pchip_derivs.chunks_mut(per_nuc).zip(nuclides) {
                    fill_one(nuc, out);
                }
            }
        }

        let nuc_scatter: Vec<PrecomputedNuclideScatter> = if n_nuc >= 4 {
            nuclides
                .par_iter()
                .map(|nuc| PrecomputedNuclideScatter::from_nuclide(nuc, ng))
                .collect()
        } else {
            nuclides
                .iter()
                .map(|nuc| PrecomputedNuclideScatter::from_nuclide(nuc, ng))
                .collect()
        };
        (pchip_derivs, nuc_scatter)
    }

    // constructors
    /// Constructs a `BondarenkoXsProvider`, precomputing all `ln(sigma0)` PCHIP slopes once.
    #[must_use]
    pub fn new(bundle: &'a NuclearDataBundle) -> Self {
        let m = bundle.manifest();
        let n_nuc = bundle.nuclides().len();

        let mut zai_to_idx = HashMap::with_capacity(n_nuc);
        for (idx, nuc) in bundle.nuclides().iter().enumerate() {
            zai_to_idx.insert(nuc.zai, idx);
        }

        let (pchip_derivs, nuc_scatter) =
            Self::precompute_nuclide_tables(m, bundle.nuclides());
        let region_tables = if bundle.has_region_nuclides() {
            let build_reg = |r: usize| {
                let reg_nucs = bundle.nuclides_for_region(r);
                if std::ptr::eq(reg_nucs, bundle.nuclides()) {
                    None
                } else {
                    Some(Self::precompute_nuclide_tables(m, reg_nucs))
                }
            };
            if m.region_ids.len() >= 2 {
                (0..m.region_ids.len())
                    .into_par_iter()
                    .map(build_reg)
                    .collect()
            } else {
                (0..m.region_ids.len()).map(build_reg).collect()
            }
        } else {
            Vec::new()
        };
        let sigma0_cache = (0..SIGMA0_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::new()))
            .collect();
        let macro_rx_indices = Self::resolve_macro_indices(m).ok();
        let bundle_zais_unique = bundle_zais_are_unique_and_ordered(bundle);

        Self {
            bundle,
            zai_to_idx,
            pchip_derivs,
            nuc_scatter,
            region_tables,
            sigma0_cache,
            macro_rx_indices,
            bundle_zais_unique,
            use_sigma0_cache: true,
            use_0d_fission_spectrum: false,
        }
    }

    /// Constructs a `BondarenkoXsProvider` reusing precomputed PCHIP slope tables from `prev`
    /// whenever every nuclide's `f_factors` buffer shares identical `Arc` backing storage.
    #[must_use]
    pub fn with_reused_pchip(prev: &Self, bundle: &'a NuclearDataBundle) -> Self {
        let m = bundle.manifest();
        let prev_m = prev.bundle.manifest();
        let same_grid = m.num_groups == prev_m.num_groups
            && m.rx_ss_names == prev_m.rx_ss_names
            && m.temperature_grid_k == prev_m.temperature_grid_k
            && m.sigma0_grid_b_asc == prev_m.sigma0_grid_b_asc;
        let same_global = same_grid
            && bundle.nuclides().len() == prev.bundle.nuclides().len()
            && bundle
                .nuclides()
                .iter()
                .zip(prev.bundle.nuclides())
                .all(|(a, b)| a.zai == b.zai && Arc::ptr_eq(&a.f_factors, &b.f_factors));
        if !same_global {
            return Self::new(bundle);
        }
        let n_nuc = bundle.nuclides().len();
        let mut zai_to_idx = HashMap::with_capacity(n_nuc);
        for (idx, nuc) in bundle.nuclides().iter().enumerate() {
            zai_to_idx.insert(nuc.zai, idx);
        }
        let ng = m.num_groups;
        let pchip_derivs = prev.pchip_derivs.clone();
        let nuc_scatter = if bundle
            .nuclides()
            .iter()
            .zip(prev.bundle.nuclides())
            .all(|(a, b)| a.scatter_l == b.scatter_l)
        {
            prev.nuc_scatter.clone()
        } else {
            bundle
                .nuclides()
                .iter()
                .map(|nuc| PrecomputedNuclideScatter::from_nuclide(nuc, ng))
                .collect()
        };
        let region_tables = if bundle.has_region_nuclides() {
            (0..m.region_ids.len())
                .map(|r| {
                    let reg_nucs = bundle.nuclides_for_region(r);
                    if std::ptr::eq(reg_nucs, bundle.nuclides()) {
                        None
                    } else if let Some(Some((prev_derivs, prev_scat))) =
                        prev.region_tables.get(r)
                        && prev.bundle.has_region_nuclides()
                        && reg_nucs.len() == prev.bundle.nuclides_for_region(r).len()
                        && reg_nucs.iter().zip(prev.bundle.nuclides_for_region(r)).all(
                            |(a, b)| {
                                a.zai == b.zai && Arc::ptr_eq(&a.f_factors, &b.f_factors)
                            },
                        )
                    {
                        let scat = if reg_nucs
                            .iter()
                            .zip(prev.bundle.nuclides_for_region(r))
                            .all(|(a, b)| a.scatter_l == b.scatter_l)
                        {
                            prev_scat.clone()
                        } else {
                            reg_nucs
                                .iter()
                                .map(|n| PrecomputedNuclideScatter::from_nuclide(n, ng))
                                .collect()
                        };
                        Some((prev_derivs.clone(), scat))
                    } else {
                        Some(Self::precompute_nuclide_tables(m, reg_nucs))
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let sigma0_cache = (0..SIGMA0_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::new()))
            .collect();
        Self {
            bundle,
            zai_to_idx,
            pchip_derivs,
            nuc_scatter,
            region_tables,
            sigma0_cache,
            macro_rx_indices: Self::resolve_macro_indices(m).ok(),
            bundle_zais_unique: bundle_zais_are_unique_and_ordered(bundle),
            use_sigma0_cache: prev.use_sigma0_cache,
            use_0d_fission_spectrum: prev.use_0d_fission_spectrum,
        }
    }

    // functions
    /// Disables the internal `sigma0` memoization map for callers that already deduplicate
    /// identical cell states before parallel evaluation (zero key/clone overhead, bit-identical).
    #[must_use]
    pub fn without_sigma0_cache(mut self) -> Self {
        self.use_sigma0_cache = false;
        self
    }

    /// Enables local 0D infinite-medium spectrum weighting for mixture `chi`, `chi_p`, `chi_d`,
    /// and `beta_i` whenever the caller passes `flux_weight = None`.
    #[must_use]
    pub fn with_0d_fission_spectrum(mut self) -> Self {
        self.use_0d_fission_spectrum = true;
        self
    }

    /// Returns the underlying immutable [`NuclearDataBundle`].
    #[must_use]
    pub fn bundle(&self) -> &'a NuclearDataBundle {
        self.bundle
    }

    /// Constructs the error returned for non-positive or non-finite temperature or `sigma0`.
    fn invalid_t_s0() -> NeutronicsError {
        NeutronicsError::InvalidInput(
            "temperature and sigma0 must be positive and finite".to_string(),
        )
    }

    /// `sqrt(T)` bracket and linear weight (shared by every reaction/group at temperature `T`).
    #[inline]
    fn t_stencil(&self, temp_k: f64) -> Result<TStencil, NeutronicsError> {
        if temp_k <= 0.0 || !temp_k.is_finite() {
            return Err(Self::invalid_t_s0());
        }
        let m = self.bundle.manifest();
        let st = temp_k.sqrt();
        let (it0, it1) = self.bundle.bracket_sqrt_t(st)?;
        let st_lo = m.sqrt_t_grid[it0];
        let st_hi = m.sqrt_t_grid[it1];
        let wt = ((st - st_lo) / (st_hi - st_lo)).clamp(0.0, 1.0);
        Ok(TStencil { it0, it1, wt })
    }

    /// `ln(sigma0)` bracket and hoisted PCHIP basis (shared across all 5 self-shielded reactions × 2 T knots).
    #[inline]
    fn s0_stencil(&self, sigma0_b: f64) -> Result<S0Stencil, NeutronicsError> {
        if sigma0_b <= 0.0 || !sigma0_b.is_finite() {
            return Err(Self::invalid_t_s0());
        }
        let ls0 = sigma0_b.ln();
        let (is0, _is1) = self.bundle.bracket_ln_sigma0(ls0)?;
        let basis =
            PchipBasis::from_grid(&self.bundle.manifest().ln_sigma0_grid_asc, is0, ls0);
        Ok(S0Stencil { is0, basis })
    }

    /// Evaluates one Bondarenko f-factor at `(temp_k [K], sigma0_b [b])` using optional
    /// precomputed `PCHIP` derivatives.
    #[inline]
    fn interp_f_factor_with_derivs(
        &self,
        nuc: &NuclideData,
        nuc_derivs: Option<(&[f64], usize)>,
        rx_ss_idx: usize,
        g: usize,
        temp_k: f64,
        sigma0_b: f64,
    ) -> Result<f64, NeutronicsError> {
        if temp_k <= 0.0
            || !temp_k.is_finite()
            || sigma0_b <= 0.0
            || !sigma0_b.is_finite()
        {
            return Err(Self::invalid_t_s0());
        }
        let ts = self.t_stencil(temp_k)?;
        let ss = self.s0_stencil(sigma0_b)?;
        self.interp_f_stencil(nuc, nuc_derivs, rx_ss_idx, g, ts, ss)
    }

    /// Bilinear `(sqrt(T), ln(sigma0))` f-factor evaluation on precomputed stencils.
    #[inline]
    fn interp_f_stencil(
        &self,
        nuc: &NuclideData,
        nuc_derivs: Option<(&[f64], usize)>,
        rx_ss_idx: usize,
        g: usize,
        ts: TStencil,
        ss: S0Stencil,
    ) -> Result<f64, NeutronicsError> {
        let m = self.bundle.manifest();
        let n_rx = m.rx_ss_names.len();
        let ng = m.num_groups;
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();
        if rx_ss_idx >= n_rx || g >= ng {
            return Err(NeutronicsError::InvalidInput(
                "rx_ss_idx or group index out of bounds".to_string(),
            ));
        }
        let expected_len = atome_kernel::interp::bondarenko_4d_len(n_rx, n_t, n_s0, ng)
            .ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "C37 4D Bondarenko table extent overflow".to_string(),
            )
        })?;
        if nuc.f_factors.len() < expected_len {
            return Err(NeutronicsError::InvalidInput(
                "f_factors table length out of bounds".to_string(),
            ));
        }
        let (is0, basis) = (ss.is0, ss.basis);
        let is1 = is0 + 1;
        let eval_t = |it: usize| -> Result<f64, NeutronicsError> {
            // Single C37-checked base offset for `(rx_ss_idx, it, 0, g)`; stride is `ng`.
            let base_it = atome_kernel::interp::bondarenko_4d_offset(
                n_rx, n_t, n_s0, ng, rx_ss_idx, it, 0, g,
            )
            .ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "C37 4D Bondarenko coordinate out of bounds".to_string(),
                )
            })?;
            match basis {
                PchipBasis::ClampLow => Ok(nuc.f_factors[base_it]),
                PchipBasis::ClampHigh => Ok(nuc.f_factors[base_it + (n_s0 - 1) * ng]),
                PchipBasis::Linear2 { w } => {
                    let y0 = nuc.f_factors[base_it + is0 * ng];
                    let y1 = nuc.f_factors[base_it + is1 * ng];
                    Ok(y0 + w * (y1 - y0))
                }
                PchipBasis::Cubic {
                    h00,
                    h10_dx,
                    h01,
                    h11_dx,
                } => {
                    let i_lo = base_it + is0 * ng;
                    let i_hi = base_it + is1 * ng;
                    let y0 = nuc.f_factors[i_lo];
                    let y1 = nuc.f_factors[i_hi];
                    let (d0, d1) = if let Some((derivs, base)) = nuc_derivs {
                        (derivs[base + i_lo], derivs[base + i_hi])
                    } else {
                        let xs = &m.ln_sigma0_grid_asc;
                        let h: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
                        let mut ys = Vec::with_capacity(n_s0);
                        for is in 0..n_s0 {
                            ys.push(nuc.f_factors[base_it + is * ng]);
                        }
                        let mut delta = vec![0.0_f64; n_s0 - 1];
                        let mut d = vec![0.0_f64; n_s0];
                        compute_pchip_slopes(xs, &h, &ys, &mut delta, &mut d);
                        (d[is0], d[is1])
                    };
                    Ok(h00 * y0 + h10_dx * d0 + h01 * y1 + h11_dx * d1)
                }
            }
        };

        let f_t0 = eval_t(ts.it0)?;
        if ts.it0 == ts.it1 {
            return Ok(f_t0);
        }
        let f_t1 = eval_t(ts.it1)?;
        Ok(f_t0 + ts.wt * (f_t1 - f_t0))
    }

    /// Returns the precomputed `PCHIP` derivative slice and base offset for `nuc` if it belongs
    /// to `self.bundle` (checked by pointer identity).
    #[inline]
    fn nuc_deriv_table(&self, nuc: &NuclideData) -> Option<(&[f64], usize)> {
        let idx = *self.zai_to_idx.get(&nuc.zai)?;
        let m = self.bundle.manifest();
        let per_nuc = m.rx_ss_names.len()
            * m.temperature_grid_k.len()
            * m.sigma0_grid_b_asc.len()
            * m.num_groups;
        let bundle_nuc = &self.bundle.nuclides()[idx];
        if std::ptr::eq(nuc, bundle_nuc) {
            return Some((&self.pchip_derivs, idx * per_nuc));
        }
        for (r, reg_tbl) in self.region_tables.iter().enumerate() {
            if let Some((derivs, _)) = reg_tbl {
                let reg_nuc = &self.bundle.nuclides_for_region(r)[idx];
                if std::ptr::eq(nuc, reg_nuc) {
                    return Some((derivs, idx * per_nuc));
                }
            }
        }
        None
    }

    /// Evaluates Bondarenko `f_factor` via bilinear interpolation in `(sqrt(T), ln(sigma0))`,
    /// clamping smoothly at grid bounds (`ATOME-SPEC-01` Eq. 3.7, `ATOME-SPEC-02` Sec. 6.4.1).
    /// Zero-allocation `O(log N)` lookup for nuclides in the provider's bundle.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if `temp_k <= 0`, `sigma0_b <= 0`, or indices are out of bounds.
    pub fn interp_f_factor(
        &self,
        nuc: &NuclideData,
        rx_ss_idx: usize,
        g: usize,
        temp_k: f64,
        sigma0_b: f64,
    ) -> Result<f64, NeutronicsError> {
        let derivs = self.nuc_deriv_table(nuc);
        self.interp_f_factor_with_derivs(nuc, derivs, rx_ss_idx, g, temp_k, sigma0_b)
    }

    /// Fixed-point Bondarenko background cross-section loop (`ATOME-SPEC-01` Eqs. 3.5–3.6).
    /// Converges to `max_k |Delta sigma0| / |sigma0| < 1e-5`.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` on missing reactions or out-of-bounds indices, or
    /// `NeutronicsError::NonConverged` if the fixed-point iteration fails to converge within 32 steps.
    pub fn solve_cell_sigma0(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        g: usize,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let m = self.bundle.manifest();
        let ng = m.num_groups;
        if region_idx >= m.region_ids.len() || g >= ng {
            return Err(NeutronicsError::InvalidInput(
                "region_idx or group index out of bounds".to_string(),
            ));
        }
        validate_mixture_inputs(zais, densities_atom_per_b_cm, temps_k)?;
        let n = zais.len();
        let [idx_t, idx_ss_t] = Self::total_rx_indices(m)?;

        let mix = self.resolve_mixture(region_idx, zais, temps_k)?;
        let mut work = vec![0.0_f64; 3 * n];
        let (s0, rest) = work.split_at_mut(n);
        let (next_s0, contrib) = rest.split_at_mut(n);
        self.solve_sigma0_into(
            region_idx,
            &mix,
            densities_atom_per_b_cm,
            g,
            [idx_t, idx_ss_t],
            None,
            s0,
            next_s0,
            contrib,
        )?;
        Ok(s0.to_vec())
    }

    /// `[rx_index("total"), rx_ss_index("total")]` for the Bondarenko `sigma0` fixed point.
    fn total_rx_indices(m: &atome_data::Manifest) -> Result<[usize; 2], NeutronicsError> {
        let idx_t = m.rx_index("total").ok_or_else(|| {
            NeutronicsError::InvalidInput("missing 'total' reaction".to_string())
        })?;
        let idx_ss_t = m.rx_ss_index("total").ok_or_else(|| {
            NeutronicsError::InvalidInput("missing 'total' f-factor".to_string())
        })?;
        Ok([idx_t, idx_ss_t])
    }

    /// Resolves mixture nuclides (bundle data, PCHIP slope base, `sqrt(T)` stencil) once per cell.
    fn resolve_mixture(
        &self,
        region_idx: usize,
        zais: &[u32],
        temps_k: &[f64],
    ) -> Result<Vec<MixNuc<'_>>, NeutronicsError> {
        let m = self.bundle.manifest();
        let per_nuc = m.rx_ss_names.len()
            * m.temperature_grid_k.len()
            * m.sigma0_grid_b_asc.len()
            * m.num_groups;
        let (nucs, derivs, scats): (
            &[NuclideData],
            &[f64],
            &[PrecomputedNuclideScatter],
        ) = match self.region_tables.get(region_idx).and_then(Option::as_ref) {
            Some((r_derivs, r_scats)) => (
                self.bundle.nuclides_for_region(region_idx),
                r_derivs.as_slice(),
                r_scats.as_slice(),
            ),
            None => (
                self.bundle.nuclides(),
                self.pchip_derivs.as_slice(),
                self.nuc_scatter.as_slice(),
            ),
        };
        zais.iter()
            .zip(temps_k)
            .map(|(&z, &t)| {
                let idx = *self.zai_to_idx.get(&z).ok_or_else(|| {
                    NeutronicsError::InvalidInput(format!(
                        "nuclide ZAI {z} missing from bundle"
                    ))
                })?;
                Ok(MixNuc {
                    nuc: &nucs[idx],
                    scat: &scats[idx],
                    derivs,
                    base: idx * per_nuc,
                    ts: self.t_stencil(t)?,
                })
            })
            .collect()
    }

    /// Resolves a mixture directly by positional index when `zais` matches the bundle order.
    fn resolve_mixture_direct(
        &self,
        region_idx: usize,
        temps_k: &[f64],
    ) -> Result<Vec<MixNuc<'_>>, NeutronicsError> {
        let m = self.bundle.manifest();
        let per_nuc = m.rx_ss_names.len()
            * m.temperature_grid_k.len()
            * m.sigma0_grid_b_asc.len()
            * m.num_groups;
        let (nucs, derivs, scats): (
            &[NuclideData],
            &[f64],
            &[PrecomputedNuclideScatter],
        ) = match self.region_tables.get(region_idx).and_then(Option::as_ref) {
            Some((r_derivs, r_scats)) => (
                self.bundle.nuclides_for_region(region_idx),
                r_derivs.as_slice(),
                r_scats.as_slice(),
            ),
            None => (
                self.bundle.nuclides(),
                self.pchip_derivs.as_slice(),
                self.nuc_scatter.as_slice(),
            ),
        };
        temps_k
            .iter()
            .enumerate()
            .map(|(idx, &t)| {
                Ok(MixNuc {
                    nuc: &nucs[idx],
                    scat: &scats[idx],
                    derivs,
                    base: idx * per_nuc,
                    ts: self.t_stencil(t)?,
                })
            })
            .collect()
    }

    /// Bondarenko `sigma0` fixed point for group `g` on a pre-resolved mixture
    /// (`rx_t = [rx_index("total"), rx_ss_index("total")]`). Converged values land in `s0`.
    #[allow(
        clippy::too_many_arguments,
        reason = "allocation-free kernel takes caller-owned scratch slices"
    )]
    fn solve_sigma0_into(
        &self,
        region_idx: usize,
        mix: &[MixNuc<'_>],
        densities_atom_per_b_cm: &[f64],
        g: usize,
        rx_t: [usize; 2],
        sigma_e_override: Option<f64>,
        s0: &mut [f64],
        next_s0: &mut [f64],
        contrib: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let m = self.bundle.manifest();
        let ng = m.num_groups;
        let [idx_t, idx_ss_t] = rx_t;
        let s0_top = *m.sigma0_grid_b_asc.last().unwrap_or(&1.0e4);
        let s0_top_stencil = self.s0_stencil(s0_top)?;
        let sigma_e = sigma_e_override.unwrap_or_else(|| {
            self.bundle.escape_xs().sigma_e_cm_inv[region_idx * ng + g]
        });
        s0.fill(s0_top);

        for iter in 0..32 {
            let mut tot_cm_inv = sigma_e;
            for (k, mx) in mix.iter().enumerate() {
                let nk = densities_atom_per_b_cm[k];
                if nk > 0.0 {
                    let ss = if iter == 0 {
                        s0_top_stencil
                    } else {
                        self.s0_stencil(s0[k])?
                    };
                    let ft = self.interp_f_stencil(
                        mx.nuc,
                        Some((mx.derivs, mx.base)),
                        idx_ss_t,
                        g,
                        mx.ts,
                        ss,
                    )?;
                    let c = nk * ft * mx.nuc.sigma_inf[idx_t * ng + g];
                    contrib[k] = c;
                    tot_cm_inv += c;
                } else {
                    contrib[k] = 0.0;
                }
            }
            let mut max_rel = 0.0_f64;
            for k in 0..mix.len() {
                let nk = densities_atom_per_b_cm[k];
                let val = if nk > 0.0 {
                    ((tot_cm_inv - contrib[k]) / nk).max(1.0e-3)
                } else {
                    s0_top
                };
                let rel = (val - s0[k]).abs() / val.abs().max(1.0e-12);
                if rel > max_rel {
                    max_rel = rel;
                }
                next_s0[k] = val;
            }
            s0.copy_from_slice(next_s0);
            if max_rel < 1.0e-5 {
                return Ok(());
            }
        }
        Err(NeutronicsError::NonConverged(format!(
            "Bondarenko sigma0 fixed-point did not converge in group {g}"
        )))
    }

    /// Evaluates macroscopic cross-sections for a single homogeneous cell/region using flat
    /// group weights (`flux_weight = None`) for mixture `chi` / `beta_i` condensation, optionally
    /// applying SPH equivalence `sph_mu[g]` (`ATOME-SPEC-01` Eq. 3.8).
    ///
    /// Note on SPH and `inv_vel`: `inv_vel[g] = mu_g * (1 / v_g)` so transient balance
    /// `(1 / v_g) * d(phi_ref)/dt = (mu_g / v_g) * d(phi_hom)/dt` holds consistently.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` or `NeutronicsError::NonConverged` if mixture inputs, `sigma0`,
    /// or `sph_mu` checks fail.
    pub fn evaluate_cell_macro_xs(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
    ) -> Result<MacroXsField, NeutronicsError> {
        self.evaluate_cell_macro_xs_weighted(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            None,
        )
    }

    /// Resolves required macroscopic and self-shielded reaction slot indices from `m`.
    fn resolve_macro_indices(
        m: &atome_data::Manifest,
    ) -> Result<MacroRxIndices, NeutronicsError> {
        let rx = [
            m.rx_index("total").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'total'".to_string())
            })?,
            m.rx_index("absorption").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'absorption'".to_string())
            })?,
            m.rx_index("capture").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'capture'".to_string())
            })?,
            m.rx_index("fission").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'fission'".to_string())
            })?,
            m.rx_index("n2n").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'n2n'".to_string())
            })?,
            m.rx_index("np").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'np'".to_string())
            })?,
            m.rx_index("nalpha").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'nalpha'".to_string())
            })?,
        ];
        let ss = [
            m.rx_ss_index("total").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'total'".to_string())
            })?,
            m.rx_ss_index("capture").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'capture'".to_string())
            })?,
            m.rx_ss_index("fission").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'fission'".to_string())
            })?,
            m.rx_ss_index("elastic").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'elastic'".to_string())
            })?,
            m.rx_ss_index("p1_transport").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'p1_transport'".to_string())
            })?,
        ];
        Ok(MacroRxIndices {
            rx,
            n3n: m.rx_index("n3n"),
            ss,
        })
    }

    /// Checks optional `sph_mu` (positive finite) and `flux_weight` (non-negative, positive sum)
    /// vectors have length `ng`.
    fn validate_sph_and_weights(
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        ng: usize,
    ) -> Result<(), NeutronicsError> {
        if let Some(mu) = sph_mu
            && (mu.len() != ng || mu.iter().any(|&v| !v.is_finite() || v <= 0.0))
        {
            return Err(NeutronicsError::InvalidInput(
                "sph_mu must have length num_groups with finite positive values"
                    .to_string(),
            ));
        }
        if let Some(fw) = flux_weight {
            if fw.len() != ng || fw.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(NeutronicsError::InvalidInput(
                    "flux_weight must have length num_groups with finite non-negative values"
                        .to_string(),
                ));
            }
            let fw_sum: f64 = fw.iter().sum();
            if !fw_sum.is_finite() || fw_sum <= 0.0 {
                return Err(NeutronicsError::InvalidInput(
                    "flux_weight sum must be finite and > 0.0".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Packs a dense row-major `[dst * ng + src]` `P0` scattering matrix into sorted CSR, always
    /// retaining diagonal slots for downstream removal-XS lookup.
    fn pack_dense_s0_csr(
        dense_s0: &[f64],
        ng: usize,
    ) -> Result<CsrMatrixF64, NeutronicsError> {
        let mut nnz = 0_usize;
        for dst in 0..ng {
            let row = &dense_s0[dst * ng..(dst + 1) * ng];
            for (src, &v) in row.iter().enumerate() {
                if v != 0.0 || dst == src {
                    nnz += 1;
                }
            }
        }
        let mut indptr = Vec::with_capacity(ng + 1);
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        for dst in 0..ng {
            indptr.push(usize_to_u32(indices.len())?);
            let row = &dense_s0[dst * ng..(dst + 1) * ng];
            for (src, &v) in row.iter().enumerate() {
                if v != 0.0 || dst == src {
                    indices.push(usize_to_u32(src)?);
                    values.push(v);
                }
            }
        }
        indptr.push(usize_to_u32(indices.len())?);
        let ng_u32 = usize_to_u32(ng)?;
        Ok(CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr,
            indices,
            values,
        })
    }

    /// Evaluates macroscopic cross-sections for a single homogeneous cell/region with optional
    /// spectrum `flux_weight[g]` for mixture `chi`, `chi_p`, `chi_d`, and `beta_i` condensation
    /// (defaults to flat unit weight when `None`), plus SPH equivalence (`ATOME-SPEC-01` Eq. 3.8).
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if inputs/shapes fail bounds checks or self-shielded
    /// elastic diagonal becomes negative, or `NeutronicsError::NonConverged` if `sigma0` fails to converge.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal per-nuclide accumulation passes group geometry and mixture scalars"
    )]
    fn accumulate_group_nuclide(
        &self,
        mx: &MixNuc<'_>,
        idx: &MacroRxIndices,
        g: usize,
        ng: usize,
        i_del: usize,
        nk: f64,
        s0_k: f64,
        w_g: f64,
        acc: &mut MacroAccum<'_>,
    ) -> Result<(), NeutronicsError> {
        let [idx_t, idx_a, idx_c, idx_f, idx_n2n, idx_np, idx_na] = idx.rx;
        let [idx_ss_t, idx_ss_c, idx_ss_f, idx_ss_el, idx_ss_p1] = idx.ss;
        let nuc = mx.nuc;
        let d_base = Some((mx.derivs, mx.base));
        let ss = self.s0_stencil(s0_k)?;
        let ts = mx.ts;

        let ft = self.interp_f_stencil(nuc, d_base, idx_ss_t, g, ts, ss)?;
        let fc = self.interp_f_stencil(nuc, d_base, idx_ss_c, g, ts, ss)?;
        let ff = self.interp_f_stencil(nuc, d_base, idx_ss_f, g, ts, ss)?;
        let fel = self.interp_f_stencil(nuc, d_base, idx_ss_el, g, ts, ss)?;
        let fp1 = self.interp_f_stencil(nuc, d_base, idx_ss_p1, g, ts, ss)?;

        let st_inf_k = nuc.sigma_inf[idx_t * ng + g];
        let sc_inf_k = nuc.sigma_inf[idx_c * ng + g];
        let sf_inf_k = nuc.sigma_inf[idx_f * ng + g];
        let snp_inf_k = nuc.sigma_inf[idx_np * ng + g];
        let sna_inf_k = nuc.sigma_inf[idx_na * ng + g];
        let other_abs_inf = (nuc.sigma_inf[idx_a * ng + g]
            - (sc_inf_k + sf_inf_k + snp_inf_k + sna_inf_k))
            .max(0.0);

        let st_k = ft * st_inf_k;
        let sc_k = fc * sc_inf_k;
        let sf_k = ff * sf_inf_k;
        let sa_k = sc_k + sf_k + ft * (snp_inf_k + sna_inf_k + other_abs_inf);
        let sn2n_k = nuc.sigma_inf[idx_n2n * ng + g];
        let sn3n_k = idx.n3n.map_or(0.0, |i| nuc.sigma_inf[i * ng + g]);

        acc.sig_t[g] += nk * st_k;
        acc.sig_a[g] += nk * sa_k;

        if sf_k != 0.0 {
            let nu_tot_k = nuc.nu_prompt[g]
                + (0..i_del).map(|d| nuc.nu_delayed[d * ng + g]).sum::<f64>();
            let nuf_k = nk * nu_tot_k * sf_k;
            acc.nu_sig_f[g] += nuf_k;
            acc.kappa_p[g] += nk * nuc.kappa_prompt_j * sf_k;
            acc.kappa_d[g] += nk * nuc.kappa_decay_j * sf_k;

            let nu_p_rate = nk * nuc.nu_prompt[g] * sf_k * w_g;
            *acc.nu_p_fiss_rate += nu_p_rate;
            *acc.total_nu_fiss_rate += nuf_k * w_g;
            if nu_p_rate != 0.0 {
                for (c, &cp) in acc.chi_p.iter_mut().zip(&nuc.chi_prompt) {
                    *c += nu_p_rate * cp;
                }
            }
            for d in 0..i_del {
                let nu_d_rate = nk * nuc.nu_delayed[d * ng + g] * sf_k * w_g;
                if nu_d_rate != 0.0 {
                    acc.nu_d_fiss_rate[d] += nu_d_rate;
                    for grp in 0..ng {
                        acc.chi_d[d * ng + grp] +=
                            nu_d_rate * nuc.chi_delayed[d * ng + grp];
                    }
                }
            }
        }

        let [raw_tr_acc, raw_t2_acc, raw_t3_acc] = &mut acc.raw_accs;
        Self::accumulate_nuclide_scatter_terms(
            nuc,
            mx.scat,
            g,
            ng,
            nk,
            st_inf_k,
            st_k,
            sa_k,
            sn2n_k,
            sn3n_k,
            fel,
            fp1,
            acc.dense_s0,
            raw_tr_acc,
            raw_t2_acc,
            raw_t3_acc,
        )
    }

    /// Evaluates macroscopic cross-sections for a single homogeneous cell/region with optional
    /// spectrum `flux_weight[g]` for mixture `chi`, `chi_p`, `chi_d`, and `beta_i` condensation
    /// (defaults to flat unit weight when `None`), plus SPH equivalence (`ATOME-SPEC-01` Eq. 3.8).
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if inputs/shapes fail bounds checks or self-shielded
    /// elastic diagonal becomes negative, or `NeutronicsError::NonConverged` if `sigma0` fails to converge.
    pub fn evaluate_cell_macro_xs_weighted(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
    ) -> Result<MacroXsField, NeutronicsError> {
        self.evaluate_cell_macro_xs_inner(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            flux_weight,
            None,
        )
    }

    /// Evaluates macroscopic cross-sections for a single heterogeneous cell using an optional
    /// per-group pin-local Sauer/Dancoff escape cross section `sigma_e_cm_inv[g]` instead of the
    /// bundle's region-homogenized `/metadata/escape_xs/sigma_e_cm_inv`.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if inputs/shapes or `sigma_e_cm_inv` checks fail, or
    /// `NeutronicsError::NonConverged` if Bondarenko `sigma0` fails to converge.
    pub fn evaluate_cell_macro_xs_with_escape(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<MacroXsField, NeutronicsError> {
        self.evaluate_cell_macro_xs_inner(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            None,
            sigma_e_cm_inv,
        )
    }

    /// Evaluates a single-state [`MacroXsState`] for one heterogeneous cell using an optional
    /// per-group pin-local escape cross section `sigma_e_cm_inv[g]`, avoiding the throwaway
    /// 1-cell [`MacroXsField`] wrapper.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if inputs/shapes or `sigma_e_cm_inv` checks fail, or
    /// `NeutronicsError::NonConverged` if Bondarenko `sigma0` fails to converge.
    pub fn evaluate_state_macro_xs_with_escape(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<MacroXsState, NeutronicsError> {
        self.evaluate_state_macro_xs_inner(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            None,
            sigma_e_cm_inv,
        )
    }

    /// Allocates and evaluates a single-cell [`MacroXsField`] with optional escape-XS override.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared single-cell macro XS evaluator supporting optional escape XS override"
    )]
    fn evaluate_cell_macro_xs_inner(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<MacroXsField, NeutronicsError> {
        let m = self.bundle.manifest();
        let (ng, i_del) = (m.num_groups, m.delayed_group_count);
        let state = self.evaluate_state_macro_xs_inner(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            flux_weight,
            sigma_e_cm_inv,
        )?;
        MacroXsField::from_single_state(1, ng, i_del, state)
            .map_err(NeutronicsError::Data)
    }

    /// Evaluates one cell exactly as [`Self::evaluate_cell_macro_xs_weighted`] and appends its
    /// state and cell reference to `out` in place.
    ///
    /// # Errors
    /// As [`Self::evaluate_cell_macro_xs_weighted`], plus `NeutronicsError::InvalidInput` if
    /// `out.n_groups` / `out.delayed_groups` do not match the bundle.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors evaluate_cell_macro_xs_weighted plus the output field"
    )]
    pub fn append_cell_macro_xs(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        out: &mut MacroXsField,
    ) -> Result<(), NeutronicsError> {
        let m = self.bundle.manifest();
        if out.n_groups != m.num_groups || out.delayed_groups != m.delayed_group_count {
            return Err(NeutronicsError::InvalidInput(
                "output MacroXsField group/family counts do not match the bundle"
                    .to_string(),
            ));
        }
        let state = self.evaluate_state_macro_xs_inner(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            flux_weight,
            None,
        )?;
        let _ = out
            .push_state_and_cell(&state)
            .map_err(NeutronicsError::Data)?;
        Ok(())
    }

    /// Validates region index, optional escape-XS override, mixture inputs, `SPH` factors,
    /// and flux weights before evaluating a macroscopic state.
    #[allow(
        clippy::too_many_arguments,
        reason = "validates region, mixture, SPH, weight, and escape override shapes"
    )]
    fn validate_eval_inputs(
        m: &atome_data::Manifest,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<(), NeutronicsError> {
        let ng = m.num_groups;
        if region_idx >= m.region_ids.len() {
            return Err(NeutronicsError::InvalidInput(
                "region_idx out of bounds".to_string(),
            ));
        }
        if let Some(ov) = sigma_e_cm_inv
            && (ov.len() != ng || ov.iter().any(|&v| !v.is_finite() || v < 0.0))
        {
            return Err(NeutronicsError::InvalidInput(
                "sigma_e_cm_inv override must have ng finite non-negative entries"
                    .to_string(),
            ));
        }
        validate_mixture_inputs(zais, densities_atom_per_b_cm, temps_k)?;
        Self::validate_sph_and_weights(sph_mu, flux_weight, ng)
    }

    /// Validates evaluation inputs and resolves the mixture (skipping ZAI duplicate scan and
    /// `HashMap` lookup when `zais` matches the prechecked bundle order).
    #[allow(
        clippy::too_many_arguments,
        reason = "validates region, mixture, SPH, weight, and escape override shapes"
    )]
    fn validate_and_resolve_mix(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<(MacroRxIndices, Vec<MixNuc<'_>>), NeutronicsError> {
        let m = self.bundle.manifest();
        let ng = m.num_groups;
        let direct_zais = self.bundle_zais_unique && zais == m.nuclide_zais.as_slice();
        if direct_zais {
            if region_idx >= m.region_ids.len() {
                return Err(NeutronicsError::InvalidInput(
                    "region_idx out of bounds".to_string(),
                ));
            }
            if let Some(ov) = sigma_e_cm_inv
                && (ov.len() != ng || ov.iter().any(|&v| !v.is_finite() || v < 0.0))
            {
                return Err(NeutronicsError::InvalidInput(
                    "sigma_e_cm_inv override must have ng finite non-negative entries"
                        .to_string(),
                ));
            }
            validate_mixture_dens_temps(zais, densities_atom_per_b_cm, temps_k)?;
            Self::validate_sph_and_weights(sph_mu, flux_weight, ng)?;
        } else {
            Self::validate_eval_inputs(
                m,
                region_idx,
                zais,
                densities_atom_per_b_cm,
                temps_k,
                sph_mu,
                flux_weight,
                sigma_e_cm_inv,
            )?;
        }
        let idx = match self.macro_rx_indices {
            Some(cached) => cached,
            None => Self::resolve_macro_indices(m)?,
        };
        let mix = if direct_zais {
            self.resolve_mixture_direct(region_idx, temps_k)?
        } else {
            self.resolve_mixture(region_idx, zais, temps_k)?
        };
        Ok((idx, mix))
    }

    /// Shared single-state macroscopic evaluation kernel supporting optional pin-local escape
    /// cross-section override `sigma_e_cm_inv` `[cm^-1]`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared state evaluator with optional pin-local escape XS override"
    )]
    fn evaluate_state_macro_xs_inner(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<MacroXsState, NeutronicsError> {
        let m = self.bundle.manifest();
        let (ng, i_del) = (m.num_groups, m.delayed_group_count);
        let (idx, mix) = self.validate_and_resolve_mix(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sph_mu,
            flux_weight,
            sigma_e_cm_inv,
        )?;
        let n_mix = zais.len();
        let s0_all = self.resolve_all_groups_sigma0_cached(
            region_idx,
            zais,
            &mix,
            densities_atom_per_b_cm,
            temps_k,
            [idx.rx[0], idx.ss[0]],
            sigma_e_cm_inv,
        )?;
        let effective_sph = sph_mu.or_else(|| self.bundle.region_sph(region_idx));

        let mut st = MacroXsState::zeros(ng, i_del);
        let out_slices = [
            st.sig_tr.as_mut_slice(),
            st.sig_t2.as_mut_slice(),
            st.d0.as_mut_slice(),
            st.d2.as_mut_slice(),
            st.inv_vel.as_mut_slice(),
        ];
        let mut dense_s0 = vec![0.0_f64; ng * ng];
        let (mut total_nu_fiss_rate, mut nu_p_fiss_rate) = (0.0_f64, 0.0_f64);
        let mut nu_d_fiss_rate = vec![0.0_f64; i_del];
        let mut acc = MacroAccum {
            sig_t: &mut st.sig_t,
            sig_a: &mut st.sig_a,
            nu_sig_f: &mut st.nu_sig_f,
            kappa_p: &mut st.kappa_prompt_sig_f,
            kappa_d: &mut st.kappa_decay_sig_f,
            nu_p_fiss_rate: &mut nu_p_fiss_rate,
            total_nu_fiss_rate: &mut total_nu_fiss_rate,
            chi_p: &mut st.chi_p,
            nu_d_fiss_rate: &mut nu_d_fiss_rate,
            chi_d: &mut st.chi_d,
            dense_s0: &mut dense_s0,
            raw_accs: [0.0_f64; 3],
        };

        self.eval_macro_groups_into(
            region_idx,
            &mix,
            densities_atom_per_b_cm,
            &idx,
            effective_sph,
            flux_weight,
            &s0_all,
            n_mix,
            out_slices,
            &mut acc,
        )?;
        if self.use_0d_fission_spectrum
            && flux_weight.is_none()
            && ng > 1
            && total_nu_fiss_rate > 0.0
        {
            self.apply_0d_fission_spectrum(
                &mix,
                densities_atom_per_b_cm,
                &idx,
                &s0_all,
                ng,
                i_del,
                &st.sig_t,
                effective_sph,
                &dense_s0,
                &mut nu_p_fiss_rate,
                &mut total_nu_fiss_rate,
                &mut nu_d_fiss_rate,
                &mut st.chi_p,
                &mut st.chi_d,
            )?;
        }
        if let Some(mu) = effective_sph {
            for dst in 0..ng {
                for src in 0..ng {
                    dense_s0[dst * ng + src] *= mu[src];
                }
            }
        }
        Self::normalize_fission_spectra(
            ng,
            i_del,
            nu_p_fiss_rate,
            total_nu_fiss_rate,
            &nu_d_fiss_rate,
            &mut st.chi_p,
            &mut st.chi_d,
            &mut st.beta_i,
            &mut st.chi,
        );

        st.sig_s0 = Arc::new(Self::pack_dense_s0_csr(&dense_s0, ng)?);
        Ok(st)
    }

    /// Resolves converged `[ng * n_mix]` `sigma0` values for a cell via bit-exact memoization.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal cell sigma0 cache lookup and fill helper"
    )]
    fn resolve_all_groups_sigma0_cached(
        &self,
        region_idx: usize,
        zais: &[u32],
        mix: &[MixNuc<'_>],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        rx_t: [usize; 2],
        sigma_e_cm_inv: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let ng = self.bundle.manifest().num_groups;
        let n_mix = mix.len();
        if !self.use_sigma0_cache {
            let mut all_s0 = vec![0.0_f64; ng * n_mix];
            let mut scratch = vec![0.0_f64; 2 * n_mix];
            let (next_s0, contrib) = scratch.split_at_mut(n_mix);
            for g in 0..ng {
                let s0_slice = &mut all_s0[g * n_mix..(g + 1) * n_mix];
                self.solve_sigma0_into(
                    region_idx,
                    mix,
                    densities_atom_per_b_cm,
                    g,
                    rx_t,
                    sigma_e_cm_inv.map(|ov| ov[g]),
                    s0_slice,
                    next_s0,
                    contrib,
                )?;
            }
            return Ok(all_s0);
        }
        let key = Sigma0CellKey::new(
            region_idx,
            zais,
            densities_atom_per_b_cm,
            temps_k,
            sigma_e_cm_inv,
        );
        let shard = &self.sigma0_cache[key.shard_index()];
        if let Ok(guard) = shard.try_read()
            && let Some(cached) = guard.get(&key)
        {
            return Ok(cached.clone());
        }
        let mut all_s0 = vec![0.0_f64; ng * n_mix];
        let mut scratch = vec![0.0_f64; 2 * n_mix];
        let (next_s0, contrib) = scratch.split_at_mut(n_mix);
        for g in 0..ng {
            let s0_slice = &mut all_s0[g * n_mix..(g + 1) * n_mix];
            self.solve_sigma0_into(
                region_idx,
                mix,
                densities_atom_per_b_cm,
                g,
                rx_t,
                sigma_e_cm_inv.map(|ov| ov[g]),
                s0_slice,
                next_s0,
                contrib,
            )?;
        }
        if let Ok(mut guard) = shard.try_write() {
            if guard.len() >= SIGMA0_SHARD_MAX_ENTRIES {
                guard.clear();
            }
            guard.insert(key, all_s0.clone());
        }
        Ok(all_s0)
    }

    /// Runs the per-group macroscopic accumulation loop, applies `SPH` equivalence `mu_g`, and
    /// computes `sig_tr`, `sig_t2`, `d0 = mu / (3 sig_tr)`, `d2 = 9 mu / (35 sig_t3)`, and `inv_vel`.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot per-group macroscopic evaluation loop takes pre-allocated output slices"
    )]
    fn eval_macro_groups_into(
        &self,
        region_idx: usize,
        mix: &[MixNuc<'_>],
        densities_atom_per_b_cm: &[f64],
        idx: &MacroRxIndices,
        effective_sph: Option<&[f64]>,
        flux_weight: Option<&[f64]>,
        s0_all: &[f64],
        n_mix: usize,
        out_slices: [&mut [f64]; 5],
        acc: &mut MacroAccum<'_>,
    ) -> Result<(), NeutronicsError> {
        let m = self.bundle.manifest();
        let (ng, i_del) = (m.num_groups, m.delayed_group_count);
        let [sig_tr, sig_t2, d0, d2, inv_vel] = out_slices;
        for g in 0..ng {
            let s0_vec = &s0_all[g * n_mix..(g + 1) * n_mix];
            let w_g = flux_weight.map_or(1.0, |fw| fw[g]);
            acc.raw_accs = [0.0_f64; 3];
            for (k, mx) in mix.iter().enumerate() {
                let nk = densities_atom_per_b_cm[k];
                if nk <= 0.0 {
                    continue;
                }
                self.accumulate_group_nuclide(
                    mx, idx, g, ng, i_del, nk, s0_vec[k], w_g, acc,
                )?;
            }
            let [raw_tr, raw_t2, raw_t3] = acc.raw_accs.map(|v| v.max(1.0e-12));
            let mu_g = effective_sph.map_or(1.0, |m_arr| m_arr[g]);
            acc.sig_t[g] *= mu_g;
            acc.sig_a[g] *= mu_g;
            acc.nu_sig_f[g] *= mu_g;
            acc.kappa_p[g] *= mu_g;
            acc.kappa_d[g] *= mu_g;
            sig_tr[g] = raw_tr / mu_g;
            sig_t2[g] = raw_t2 * mu_g;
            d0[g] = mu_g / (3.0 * raw_tr);
            d2[g] = mu_g * (9.0 / (35.0 * raw_t3));
            inv_vel[g] = mu_g * self.bundle.inv_velocity_s_per_cm()[region_idx * ng + g];
        }
        Ok(())
    }

    /// Accumulates one nuclide's self-shielded `P0` scattering column (solving the elastic
    /// diagonal by balance `sig_t - sig_a + n2n + 2*n3n - off_diag`) and `P1`/`P2`/`P3` totals.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot per-nuclide scattering closure accumulates P0 matrix and SP3 higher-moment totals in-place"
    )]
    fn accumulate_nuclide_scatter_terms(
        nuc: &NuclideData,
        scat: &PrecomputedNuclideScatter,
        g: usize,
        ng: usize,
        nk: f64,
        st_inf_k: f64,
        st_k: f64,
        sa_k: f64,
        sn2n_k: f64,
        sn3n_k: f64,
        fel: f64,
        fp1: f64,
        dense_s0: &mut [f64],
        raw_tr_acc: &mut f64,
        raw_t2_acc: &mut f64,
        raw_t3_acc: &mut f64,
    ) -> Result<(), NeutronicsError> {
        let mut off_diag_el_k = 0.0_f64;
        let col_start = scat.s0_col_offsets[g];
        let col_end = scat.s0_col_offsets[g + 1];
        for k_idx in col_start..col_end {
            let dst = scat.s0_col_dst[k_idx];
            let val = fel * scat.s0_col_val[k_idx];
            off_diag_el_k += val;
            dense_s0[dst * ng + g] += nk * val;
        }
        let raw_diag_k = st_k - sa_k + sn2n_k + 2.0 * sn3n_k - off_diag_el_k;
        let diag_tol = -1.0e-11 * st_k.abs().max(1.0);
        if raw_diag_k < diag_tol {
            return Err(NeutronicsError::InvalidInput(format!(
                "nuclide {} group {g} negative implied self-shielded elastic diagonal {raw_diag_k:.6e}",
                nuc.zai
            )));
        }
        dense_s0[g * ng + g] += nk * raw_diag_k.max(0.0);

        let s1_out_inf_k = scat.s1_out_inf[g];
        let str_inf_k = if st_inf_k - s1_out_inf_k > 0.0 {
            st_inf_k - s1_out_inf_k
        } else {
            st_inf_k
        };
        *raw_tr_acc += nk * fp1 * str_inf_k;

        let s2_diag_k = fel * scat.s2_diag[g];
        let s3_diag_k = fel * scat.s3_diag[g];
        *raw_t2_acc += nk
            * if st_k - s2_diag_k > 0.0 {
                st_k - s2_diag_k
            } else {
                st_k
            };
        *raw_t3_acc += nk
            * if st_k - s3_diag_k > 0.0 {
                st_k - s3_diag_k
            } else {
                st_k
            };
        Ok(())
    }

    /// Solves the local 0D infinite-medium balance on the un-SPH'd macroscopic operator
    /// `(sig_t_raw - dense_s0) phi_0d = chi_0` and re-condenses mixture `chi_p`, `chi_d`, and
    /// `beta_i` using `phi_0d` so thermal 1/v fission peaks do not dominate fast-reactor mixtures.
    #[allow(
        clippy::too_many_arguments,
        reason = "re-condenses prompt/delayed fission spectra on local 0D slowing-down weights"
    )]
    fn apply_0d_fission_spectrum(
        &self,
        mix: &[MixNuc<'_>],
        densities_atom_per_b_cm: &[f64],
        idx: &MacroRxIndices,
        s0_all: &[f64],
        ng: usize,
        i_del: usize,
        sig_t_sph: &[f64],
        effective_sph: Option<&[f64]>,
        dense_s0_raw: &[f64],
        nu_p_fiss_rate: &mut f64,
        total_nu_fiss_rate: &mut f64,
        nu_d_fiss_rate: &mut [f64],
        chi_p: &mut [f64],
        chi_d: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let mut phi_0d = Self::solve_0d_spectrum_from_raw(
            ng,
            sig_t_sph,
            effective_sph,
            dense_s0_raw,
            chi_p,
        );
        let phi_sum: f64 = phi_0d.iter().sum();
        if phi_sum > 0.0 && phi_sum.is_finite() {
            for v in &mut phi_0d {
                *v /= phi_sum;
            }
            self.recondense_fission_spectra_weighted(
                mix,
                densities_atom_per_b_cm,
                idx,
                s0_all,
                &phi_0d,
                ng,
                i_del,
                nu_p_fiss_rate,
                total_nu_fiss_rate,
                nu_d_fiss_rate,
                chi_p,
                chi_d,
            )?;
        }
        Ok(())
    }

    /// Solves the 0D infinite-medium balance `(Sigma_t - Sigma_s0) phi = chi_0` for a cell's
    /// local slowing-down spectrum (`phi[g] >= 0`). Handles both pure downscatter (1 exact
    /// forward sweep) and optional upscatter (Gauss-Seidel sweeps).
    fn solve_0d_spectrum_from_raw(
        ng: usize,
        sig_t_sph: &[f64],
        effective_sph: Option<&[f64]>,
        dense_s0_raw: &[f64],
        chi_p_unnorm: &[f64],
    ) -> Vec<f64> {
        let chi_sum: f64 = chi_p_unnorm.iter().copied().filter(|&v| v > 0.0).sum();
        let mut src = vec![0.0_f64; ng];
        if chi_sum > 0.0 {
            for g in 0..ng {
                src[g] = chi_p_unnorm[g].max(0.0) / chi_sum;
            }
        } else {
            src[0] = 1.0;
        }
        let mut has_upscat = false;
        'scan: for dst in 0..ng {
            for s in (dst + 1)..ng {
                if dense_s0_raw[dst * ng + s] > 0.0 {
                    has_upscat = true;
                    break 'scan;
                }
            }
        }
        let mut phi = vec![0.0_f64; ng];
        let max_sweeps = if has_upscat { 16 } else { 1 };
        for _ in 0..max_sweeps {
            let mut max_diff = 0.0_f64;
            for g in 0..ng {
                let mu_g = effective_sph.map_or(1.0, |m| m[g]);
                let sig_t_raw = if mu_g > 0.0 {
                    sig_t_sph[g] / mu_g
                } else {
                    sig_t_sph[g]
                };
                let diag = (sig_t_raw - dense_s0_raw[g * ng + g]).max(1.0e-12);
                let mut rhs = src[g];
                let row = g * ng;
                for s in 0..ng {
                    if s != g {
                        rhs += dense_s0_raw[row + s] * phi[s];
                    }
                }
                let next = (rhs / diag).max(0.0);
                max_diff = max_diff.max((next - phi[g]).abs());
                phi[g] = next;
            }
            if max_diff < 1.0e-12 {
                break;
            }
        }
        phi
    }

    /// Re-accumulates mixture prompt/delayed fission spectra and delayed fission rates weighted
    /// by the converged local 0D spectrum `phi_w`.
    #[allow(
        clippy::too_many_arguments,
        reason = "re-condenses prompt/delayed fission spectra and beta_i on converged 0D weights"
    )]
    fn recondense_fission_spectra_weighted(
        &self,
        mix: &[MixNuc<'_>],
        densities_atom_per_b_cm: &[f64],
        idx: &MacroRxIndices,
        s0_all: &[f64],
        phi_w: &[f64],
        ng: usize,
        i_del: usize,
        nu_p_fiss_rate: &mut f64,
        total_nu_fiss_rate: &mut f64,
        nu_d_fiss_rate: &mut [f64],
        chi_p: &mut [f64],
        chi_d: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let idx_f = idx.rx[3];
        let idx_ss_f = idx.ss[2];
        let n_mix = mix.len();
        *nu_p_fiss_rate = 0.0;
        *total_nu_fiss_rate = 0.0;
        nu_d_fiss_rate.fill(0.0);
        chi_p.fill(0.0);
        chi_d.fill(0.0);
        for g in 0..ng {
            let w_g = phi_w[g];
            if w_g <= 0.0 {
                continue;
            }
            let s0_vec = &s0_all[g * n_mix..(g + 1) * n_mix];
            for (k, mx) in mix.iter().enumerate() {
                let nk = densities_atom_per_b_cm[k];
                if nk <= 0.0 {
                    continue;
                }
                let sf_inf_k = mx.nuc.sigma_inf[idx_f * ng + g];
                if sf_inf_k == 0.0 {
                    continue;
                }
                let ss = self.s0_stencil(s0_vec[k])?;
                let ff = self.interp_f_stencil(
                    mx.nuc,
                    Some((mx.derivs, mx.base)),
                    idx_ss_f,
                    g,
                    mx.ts,
                    ss,
                )?;
                let sf_k = ff * sf_inf_k;
                if sf_k == 0.0 {
                    continue;
                }
                let nu_tot_k = mx.nuc.nu_prompt[g]
                    + (0..i_del)
                        .map(|d| mx.nuc.nu_delayed[d * ng + g])
                        .sum::<f64>();
                let nuf_k = nk * nu_tot_k * sf_k;
                let nu_p_rate = nk * mx.nuc.nu_prompt[g] * sf_k * w_g;
                *nu_p_fiss_rate += nu_p_rate;
                *total_nu_fiss_rate += nuf_k * w_g;
                if nu_p_rate != 0.0 {
                    for (c, &cp) in chi_p.iter_mut().zip(&mx.nuc.chi_prompt) {
                        *c += nu_p_rate * cp;
                    }
                }
                for d in 0..i_del {
                    let nu_d_rate = nk * mx.nuc.nu_delayed[d * ng + g] * sf_k * w_g;
                    if nu_d_rate != 0.0 {
                        nu_d_fiss_rate[d] += nu_d_rate;
                        for grp in 0..ng {
                            chi_d[d * ng + grp] +=
                                nu_d_rate * mx.nuc.chi_delayed[d * ng + grp];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Normalizes `chi_p`, `chi_d`, and `beta_i` and forms total `chi = (1 - beta) chi_p + sum beta_i chi_d`.
    #[allow(
        clippy::too_many_arguments,
        reason = "in-place normalization across steady, prompt, and delayed spectrum slices"
    )]
    fn normalize_fission_spectra(
        ng: usize,
        i_del: usize,
        nu_p_fiss_rate: f64,
        total_nu_fiss_rate: f64,
        nu_d_fiss_rate: &[f64],
        chi_p: &mut [f64],
        chi_d: &mut [f64],
        beta_i: &mut [f64],
        chi: &mut [f64],
    ) {
        if nu_p_fiss_rate > 0.0 {
            for v in chi_p.iter_mut() {
                *v /= nu_p_fiss_rate;
            }
        }
        for d in 0..i_del {
            if nu_d_fiss_rate[d] > 0.0 {
                for grp in 0..ng {
                    chi_d[d * ng + grp] /= nu_d_fiss_rate[d];
                }
            }
            if total_nu_fiss_rate > 0.0 {
                beta_i[d] = nu_d_fiss_rate[d] / total_nu_fiss_rate;
            }
        }
        if total_nu_fiss_rate > 0.0 {
            let beta_tot: f64 = beta_i.iter().sum();
            for grp in 0..ng {
                let mut val = (1.0 - beta_tot) * chi_p[grp];
                for d in 0..i_del {
                    val += beta_i[d] * chi_d[d * ng + grp];
                }
                chi[grp] = val;
            }
        }
    }

    /// Resolves required and optional reaction indices from `m` for shielded microscopic XS output.
    fn resolve_shielded_rx_indices(
        m: &atome_data::Manifest,
    ) -> Result<ShieldedRxIndices, NeutronicsError> {
        Ok(ShieldedRxIndices {
            a: m.rx_index("absorption").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'absorption'".to_string())
            })?,
            c: m.rx_index("capture").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'capture'".to_string())
            })?,
            f: m.rx_index("fission").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'fission'".to_string())
            })?,
            n2n: m.rx_index("n2n").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'n2n'".to_string())
            })?,
            n3n: m.rx_index("n3n"),
            nnp: m.rx_index("nn_prime").or_else(|| m.rx_index("inelastic")),
            np: m.rx_index("np").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'np'".to_string())
            })?,
            na: m.rx_index("nalpha").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing 'nalpha'".to_string())
            })?,
            dest: m.rx_index("dest"),
            ss_c: m.rx_ss_index("capture").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'capture'".to_string())
            })?,
            ss_f: m.rx_ss_index("fission").ok_or_else(|| {
                NeutronicsError::InvalidInput("missing ss 'fission'".to_string())
            })?,
        })
    }

    /// Evaluates self-shielded microscopic cross sections in barn for every requested nuclide
    /// (including zero-density daughters at infinite dilution) for Bateman matrix assembly.
    ///
    /// # Errors
    /// Returns `NeutronicsError::InvalidInput` if inputs/shapes fail bounds checks, or
    /// `NeutronicsError::NonConverged` if Bondarenko `sigma0` iteration fails to converge.
    pub fn evaluate_cell_shielded_micro_xs(
        &self,
        region_idx: usize,
        zais: &[u32],
        densities_atom_per_b_cm: &[f64],
        temps_k: &[f64],
        sph_mu: Option<&[f64]>,
    ) -> Result<ShieldedMicroXs, NeutronicsError> {
        let m = self.bundle.manifest();
        let ng = m.num_groups;
        if region_idx >= m.region_ids.len() {
            return Err(NeutronicsError::InvalidInput(
                "region_idx out of bounds".to_string(),
            ));
        }
        validate_mixture_inputs(zais, densities_atom_per_b_cm, temps_k)?;
        Self::validate_sph_and_weights(sph_mu, None, ng)?;

        let sr = Self::resolve_shielded_rx_indices(m)?;
        let [idx_t, idx_ss_t] = Self::total_rx_indices(m)?;
        let mix = self.resolve_mixture(region_idx, zais, temps_k)?;
        let n_mix = zais.len();
        let s0_all = self.resolve_all_groups_sigma0_cached(
            region_idx,
            zais,
            &mix,
            densities_atom_per_b_cm,
            temps_k,
            [idx_t, idx_ss_t],
            None,
        )?;
        let effective_sph = sph_mu.or_else(|| self.bundle.region_sph(region_idx));
        let len = zais.len() * ng;
        let mut out = ShieldedMicroXs {
            n_nuclides: zais.len(),
            n_groups: ng,
            zais: zais.to_vec(),
            sigma_capture: vec![0.0_f64; len],
            sigma_fission: vec![0.0_f64; len],
            sigma_n2n: vec![0.0_f64; len],
            sigma_n3n: vec![0.0_f64; len],
            sigma_np: vec![0.0_f64; len],
            sigma_nalpha: vec![0.0_f64; len],
            sigma_nn_prime: vec![0.0_f64; len],
            sigma_other_abs: vec![0.0_f64; len],
            sigma_dest: vec![0.0_f64; len],
        };

        for g in 0..ng {
            let s0_vec = &s0_all[g * n_mix..(g + 1) * n_mix];
            let mu_g = effective_sph.map_or(1.0, |m_arr| m_arr[g]);
            for (k, mx) in mix.iter().enumerate() {
                let nuc = mx.nuc;
                let d_base = Some((mx.derivs, mx.base));
                let ss = self.s0_stencil(s0_vec[k])?;

                let ft = self.interp_f_stencil(nuc, d_base, idx_ss_t, g, mx.ts, ss)?;
                let fc = self.interp_f_stencil(nuc, d_base, sr.ss_c, g, mx.ts, ss)?;
                let ff = self.interp_f_stencil(nuc, d_base, sr.ss_f, g, mx.ts, ss)?;

                let sc_inf_k = nuc.sigma_inf[sr.c * ng + g];
                let sf_inf_k = nuc.sigma_inf[sr.f * ng + g];
                let sa_inf_k = nuc.sigma_inf[sr.a * ng + g];
                let sn2n_inf_k = nuc.sigma_inf[sr.n2n * ng + g];
                let sn3n_inf_k = sr.n3n.map_or(0.0, |i| nuc.sigma_inf[i * ng + g]);
                let snp_inf_k = nuc.sigma_inf[sr.np * ng + g];
                let sna_inf_k = nuc.sigma_inf[sr.na * ng + g];
                let snnp_inf_k = sr.nnp.map_or(0.0, |i| nuc.sigma_inf[i * ng + g]);

                let other_abs_inf =
                    (sa_inf_k - (sc_inf_k + sf_inf_k + snp_inf_k + sna_inf_k)).max(0.0);
                let other_dest_inf = sr.dest.map_or(0.0, |i| {
                    (nuc.sigma_inf[i * ng + g]
                        - (sa_inf_k + sn2n_inf_k + sn3n_inf_k + snnp_inf_k))
                        .max(0.0)
                });

                let sc_k = fc * sc_inf_k * mu_g;
                let sf_k = ff * sf_inf_k * mu_g;
                let sn2n_k = sn2n_inf_k * mu_g;
                let sn3n_k = sn3n_inf_k * mu_g;
                let snp_k = ft * snp_inf_k * mu_g;
                let sna_k = ft * sna_inf_k * mu_g;
                let snnp_k = snnp_inf_k * mu_g;
                let other_abs_k = ft * other_abs_inf * mu_g;
                let other_dest_k = other_dest_inf * mu_g;

                let off = k * ng + g;
                out.sigma_capture[off] = sc_k;
                out.sigma_fission[off] = sf_k;
                out.sigma_n2n[off] = sn2n_k;
                out.sigma_n3n[off] = sn3n_k;
                out.sigma_np[off] = snp_k;
                out.sigma_nalpha[off] = sna_k;
                out.sigma_nn_prime[off] = snnp_k;
                out.sigma_other_abs[off] = other_abs_k;
                out.sigma_dest[off] = sc_k
                    + sf_k
                    + sn2n_k
                    + sn3n_k
                    + snp_k
                    + sna_k
                    + snnp_k
                    + other_abs_k
                    + other_dest_k;
            }
        }
        Ok(out)
    }
}

/// Self-shielded (and optionally SPH-scaled) microscopic cross sections `[n_nuclides * n_groups]`
/// in barn for Bateman depletion matrix assembly (`ATOME-SPEC-01` Eqs. 4.2, 4.7).
#[derive(Clone, Debug, PartialEq)]
pub struct ShieldedMicroXs {
    /// Number of nuclides requested.
    pub n_nuclides: usize,
    /// Number of multigroup energy bins `G`.
    pub n_groups: usize,
    /// Ordered canonical `ZAI` keys matching input query (`len == n_nuclides`).
    pub zais: Vec<u32>,
    /// Radiative capture `MT=102` (`[k * n_groups + g]`).
    pub sigma_capture: Vec<f64>,
    /// Total fission `MT=18` (`[k * n_groups + g]`).
    pub sigma_fission: Vec<f64>,
    /// `(n,2n)` `MT=16` (`[k * n_groups + g]`).
    pub sigma_n2n: Vec<f64>,
    /// `(n,3n)` `MT=17` (`[k * n_groups + g]`).
    pub sigma_n3n: Vec<f64>,
    /// `(n,p)` `MT=103` (`[k * n_groups + g]`).
    pub sigma_np: Vec<f64>,
    /// `(n,alpha)` `MT=107` (`[k * n_groups + g]`).
    pub sigma_nalpha: Vec<f64>,
    /// Isomeric inelastic excitation `(n,n')` (`[k * n_groups + g]`).
    pub sigma_nn_prime: Vec<f64>,
    /// Residual absorption channels (`MT=104..106, 108..117`) when `absorption > c + f + np + na`.
    pub sigma_other_abs: Vec<f64>,
    /// Bateman total destruction cross section `sigma_dest` (`[k * n_groups + g]`),
    /// distinct from neutronic absorption `sigma_a`.
    pub sigma_dest: Vec<f64>,
}

// - functions section                                                                - //

/// Evaluates the exact closed-form two-group infinite-medium eigenvalue `k_inf`
/// (`ATOME-SPEC-01` Eq. 7.2: `G = 2`, `chi_1 = 1`, `chi_2 = 0`, zero upscatter).
/// Uses actual removal from `sig_t - sig_s0(g->g)` or `sig_a + sig_s0(1->2)` consistently
/// (note: when `(n,2n) = 0`, `sig_t1 - sig_s0(1->1) = sig_a1 + sig_s0(1->2)`).
///
/// # Errors
/// Returns `NeutronicsError::InvalidInput` if `n_groups != 2`, `cell >= n_cells`, or removal XS is non-positive.
pub fn two_group_kinf(xs: &MacroXsField, cell: usize) -> Result<f64, NeutronicsError> {
    if xs.n_groups != 2 || cell >= xs.n_cells {
        return Err(NeutronicsError::InvalidInput(
            "two_group_kinf requires n_groups == 2 and valid cell index".to_string(),
        ));
    }
    let s0 = xs.sig_s0_cell(cell);
    let sig_1_to_2 = {
        let (start, end) = csr_row_range(&s0.indptr, 1);
        let mut v = 0.0;
        for k in start..end {
            if s0.indices[k] == 0 {
                v = s0.values[k];
            }
        }
        v
    };
    let rem1 = xs.sig_t(cell, 0) - s0.diag_entry(0);
    let rem2 = xs.sig_t(cell, 1) - s0.diag_entry(1);
    if rem1 <= 0.0 || rem2 <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "non-positive removal cross-section in two_group_kinf".to_string(),
        ));
    }
    let nuf1 = xs.nu_sig_f(cell, 0);
    let nuf2 = xs.nu_sig_f(cell, 1);
    Ok(nuf1 / rem1 + (sig_1_to_2 / rem1) * (nuf2 / rem2))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::{
        DecayBranching, DecayHeatMetadata, EscapeXsMetadata, FissionYields, Manifest,
        TransmutationBranching, encode_strictly_ascending_f64_keys,
    };

    fn synthetic_u235(f_factors: Vec<f64>) -> NuclideData {
        let mut sig_inf = vec![0.0; 9 * 2];
        sig_inf[0] = 10.0;
        sig_inf[1] = 25.0;
        sig_inf[2] = 2.0;
        sig_inf[3] = 8.0;
        sig_inf[4] = 0.5;
        sig_inf[5] = 2.0;
        sig_inf[6] = 1.5;
        sig_inf[7] = 6.0;
        sig_inf[14] = 3.75;
        sig_inf[15] = 14.58;
        let s0_csr = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![6.8, 1.2, 17.0],
        };
        let zero = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 0, 0],
            indices: vec![],
            values: vec![],
        };
        NuclideData {
            zai: 922_350,
            atomic_mass_amu: 235.044,
            decay_lambda_s_inv: 0.0,
            lambda_sf_s_inv: 0.0,
            kappa_prompt_j: 3.1e-11,
            kappa_decay_j: 1.4e-12,
            kappa_capture_j: 1.0e-12,
            sigma_inf: sig_inf,
            f_factors: f_factors.into(),
            scatter_l: vec![s0_csr, zero.clone(), zero.clone(), zero],
            chi_prompt: vec![1.0, 0.0],
            chi_delayed: vec![1.0, 0.0],
            nu_prompt: vec![2.48375, 2.414_205],
            nu_delayed: vec![0.01625, 0.015_795],
            decay_branching: DecayBranching {
                mode_id: vec![],
                target_zais: vec![],
                branching_ratios: vec![],
            },
            transmutation_branching: TransmutationBranching {
                rx_id: vec![],
                target_zais: vec![],
                isomeric_ratios: vec![],
            },
            fission_yields: FissionYields {
                incident_energies_ev: vec![],
                product_zais: vec![],
                indep_yields: vec![],
                cum_yields: vec![],
                sf_product_zais: vec![],
                sf_yields: vec![],
            },
        }
    }

    fn synthetic_test_bundle() -> NuclearDataBundle {
        let temps: Vec<f64> = vec![293.6, 600.0, 900.0, 1200.0];
        let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
        let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t").unwrap();
        let s0_asc: Vec<f64> = vec![10.0, 100.0, 1000.0, 10000.0];
        let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
        let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0").unwrap();

        let n_t = temps.len();
        let n_s0 = s0_asc.len();
        let ng = 2;
        let base = [0.85, 0.80, 0.88, 0.90, 0.92];
        let slopes_t = [0.002, 0.003, 0.0015, 0.001, 0.0008];
        let slopes_s0 = [0.012, 0.015, 0.008, 0.006, 0.005];
        let mut f_factors = vec![1.0; 5 * n_t * n_s0 * ng];
        let st0 = 293.6_f64.sqrt();
        for rx in 0..5 {
            for t in 0..n_t {
                for s in 0..n_s0 {
                    let val = base[rx]
                        + slopes_t[rx] * (sqrt_t[t] - st0)
                        + slopes_s0[rx] * ln_s0[s];
                    for g in 0..ng {
                        f_factors[(((rx * n_t + t) * n_s0 + s) * ng) + g] = val;
                    }
                }
            }
        }
        let u235 = synthetic_u235(f_factors);

        NuclearDataBundle::try_new(
            Manifest {
                schema_version: "1.0.0".to_string(),
                library_id: "TEST-2G".to_string(),
                sha256_provenance: "0".repeat(64),
                bundle_sha256: "0".repeat(64),
                njoy_version: "2016.78".to_string(),
                openmc_version: "0.15.0".to_string(),
                hdf5_version: "2.3.0".to_string(),
                energy_bounds_ev: vec![1.964e7, 1.0e5, 1.0e-5],
                num_groups: 2,
                delayed_group_count: 1,
                delayed_lambda_s_inv: vec![0.08],
                legendre_order_max: 3,
                allow_upscatter: false,
                temperature_grid_k: temps,
                sqrt_t_grid: sqrt_t,
                sqrt_t_keys,
                sigma0_grid_b_raw: s0_asc.clone(),
                sigma0_grid_b_asc: s0_asc,
                ln_sigma0_grid_asc: ln_s0,
                ln_sigma0_keys: ln_s0_keys,
                sigma0_was_reversed: false,
                region_ids: vec!["core".to_string()],
                rx_names: vec![
                    "total",
                    "absorption",
                    "capture",
                    "fission",
                    "n2n",
                    "np",
                    "nalpha",
                    "nu_fission",
                    "dest",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                rx_ss_names: vec![
                    "total",
                    "capture",
                    "fission",
                    "elastic",
                    "p1_transport",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                nuclide_zais: vec![922_350],
            },
            vec![1.0e-9, 5.0e-7],
            EscapeXsMetadata {
                bell_factor: 1.2,
                mean_chord_cm: vec![0.6],
                dancoff: vec![0.35, 0.35],
                sigma_e_cm_inv: vec![1.15, 1.15],
            },
            DecayHeatMetadata {
                alpha_h: vec![1.0],
                lambda_h_s_inv: vec![0.01],
            },
            None,
            vec![u235],
        )
        .unwrap()
    }

    #[test]
    fn sqrt_t_and_ln_sigma0_interp_matches_analytic_to_1e15() {
        let bundle = synthetic_test_bundle();
        let prov = BondarenkoXsProvider::new(&bundle);
        let nuc = &bundle.nuclides()[0];

        let t = 742.5_f64;
        let s0 = 315.0_f64;
        let expected = 0.80 + 0.003 * (t.sqrt() - 293.6_f64.sqrt()) + 0.015 * s0.ln();
        let got = prov.interp_f_factor(nuc, 1, 0, t, s0).unwrap();
        assert!(
            (got - expected).abs() < 1e-15,
            "got={got} expected={expected}"
        );
    }

    #[test]
    fn two_group_kinf_matches_spec_eq_7_2() {
        let bundle = synthetic_test_bundle();
        let prov = BondarenkoXsProvider::new(&bundle);
        let xs = prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.005], &[750.0], None)
            .unwrap();
        let kinf = two_group_kinf(&xs, 0).unwrap();

        // Direct Eq. 7.2 check using evaluated macro_xs:
        let s12 = 0.005
            * prov
                .interp_f_factor(&bundle.nuclides()[0], 3, 0, 750.0, 230.0)
                .unwrap()
            * 1.2;
        let rem1 = xs.sig_a(0, 0) + s12;
        let k_eq72 = xs.nu_sig_f(0, 0) / rem1
            + (s12 / rem1) * (xs.nu_sig_f(0, 1) / xs.sig_a(0, 1));
        assert!((kinf - k_eq72).abs() < 1e-12, "kinf={kinf} k_eq72={k_eq72}");
    }

    #[test]
    fn pchip_ln_sigma0_outperforms_linear_on_nonlinear_bondarenko_and_uses_bundle_sph() {
        let base = synthetic_test_bundle();
        let s0_grid: Vec<f64> = vec![1.0, 10.0, 100.0, 1000.0, 1.0e4, 1.0e6];
        let ln_grid: Vec<f64> = s0_grid.iter().map(|&v| v.ln()).collect();
        let ln_keys: Vec<u64> = ln_grid
            .iter()
            .map(|&v| atome_data::f64_order_key(v))
            .collect();
        let mut m = base.manifest().clone();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = s0_grid.len();
        let ng = m.num_groups;
        let n_rx_ss = m.rx_ss_names.len();

        let exact_f = |s0: f64| -> f64 { (s0 + 18.0) / (s0 + 30.0) };
        let mut f_factors = vec![1.0_f64; n_rx_ss * n_t * n_s0 * ng];
        for rx in 0..n_rx_ss {
            for it in 0..n_t {
                for (is, &s0) in s0_grid.iter().enumerate() {
                    for g in 0..ng {
                        let idx = ((((rx * n_t) + it) * n_s0 + is) * ng) + g;
                        f_factors[idx] = exact_f(s0);
                    }
                }
            }
        }
        m.sigma0_grid_b_raw = s0_grid.clone();
        m.sigma0_grid_b_asc = s0_grid;
        m.ln_sigma0_grid_asc = ln_grid.clone();
        m.ln_sigma0_keys = ln_keys;
        let mut nucs = base.nuclides().to_vec();
        nucs[0].f_factors = f_factors.into();
        let bundle = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            Some(vec![0.92, 0.85]),
            nucs,
        )
        .unwrap();

        let prov = BondarenkoXsProvider::new(&bundle);
        // Query midpoints inside the Bondarenko resonance transition region [10, 100] and [100, 1000]
        let mut prev_val = 0.0;
        let mut sse_pchip = 0.0_f64;
        let mut sse_lin = 0.0_f64;
        for &s_query in &[3.0, 15.0, 35.0, 70.0, 250.0, 600.0, 3000.0] {
            let pchip = prov
                .interp_f_factor(&bundle.nuclides()[0], 1, 0, 600.0, s_query)
                .unwrap();
            assert!(pchip > 0.0 && pchip <= 1.0 && pchip > prev_val);
            prev_val = pchip;

            let (i0, i1) = atome_data::find_bracket_f64(
                &bundle.manifest().ln_sigma0_grid_asc,
                &bundle.manifest().ln_sigma0_keys,
                s_query.ln(),
            )
            .unwrap();
            let w = (s_query.ln() - ln_grid[i0]) / (ln_grid[i1] - ln_grid[i0]);
            let lin = exact_f(bundle.manifest().sigma0_grid_b_asc[i0]) * (1.0 - w)
                + exact_f(bundle.manifest().sigma0_grid_b_asc[i1]) * w;
            let ex = exact_f(s_query);
            sse_pchip += (pchip - ex).powi(2);
            sse_lin += (lin - ex).powi(2);
        }
        assert!(
            sse_pchip < 0.5 * sse_lin,
            "PCHIP SSE {sse_pchip} not strictly < 0.5 * linear SSE {sse_lin}"
        );

        // Verify bundle-embedded SPH factors apply automatically when sph_mu = None, and match explicit Some(&[1, 1]) * mu
        let xs_sph = prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.005], &[750.0], None)
            .unwrap();
        let xs_unit = prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.005], &[750.0], Some(&[1.0, 1.0]))
            .unwrap();
        assert!((xs_sph.sig_t(0, 0) - 0.92 * xs_unit.sig_t(0, 0)).abs() < 1e-14);
        assert!((xs_sph.d0(0, 1) - 0.85 * xs_unit.d0(0, 1)).abs() < 1e-14);
        assert!(
            (xs_sph.sig_s0_cell(0).values[1] - 0.92 * xs_unit.sig_s0_cell(0).values[1])
                .abs()
                < 1e-14
        );
        assert!((xs_sph.inv_vel(0, 0) - 0.92 * xs_unit.inv_vel(0, 0)).abs() < 1e-22);
        assert!((xs_sph.inv_vel(0, 1) - 0.85 * xs_unit.inv_vel(0, 1)).abs() < 1e-20);
    }

    #[test]
    fn b10_nalpha_absorption_is_counted_once_cr_x01() {
        let base = synthetic_test_bundle();
        let mut m = base.manifest().clone();
        m.nuclide_zais.push(50_100);

        let b10_t = [12.0_f64, 520.0];
        let b10_c = [0.001_f64, 0.05]; // MT102 ONLY
        let b10_np = [0.02_f64, 0.0];
        let b10_na = [4.5_f64, 500.0]; // MT107 (n,alpha)
        let b10_a = [
            b10_c[0] + b10_np[0] + b10_na[0],
            b10_c[1] + b10_np[1] + b10_na[1],
        ];
        let mut b10_sig = vec![0.0_f64; 9 * 2];
        b10_sig[..2].copy_from_slice(&b10_t);
        b10_sig[2..4].copy_from_slice(&b10_a);
        b10_sig[4..6].copy_from_slice(&b10_c);
        b10_sig[10..12].copy_from_slice(&b10_np);
        b10_sig[12..14].copy_from_slice(&b10_na);
        b10_sig[16..18].copy_from_slice(&b10_a);
        let b10_s0 = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![b10_t[0] - b10_a[0] - 0.5, 0.5, b10_t[1] - b10_a[1]],
        };
        let zero = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 0, 0],
            indices: vec![],
            values: vec![],
        };
        let b10 = NuclideData {
            zai: 50_100,
            atomic_mass_amu: 10.012_937,
            decay_lambda_s_inv: 0.0,
            lambda_sf_s_inv: 0.0,
            kappa_prompt_j: 0.0,
            kappa_decay_j: 0.0,
            kappa_capture_j: 0.0,
            sigma_inf: b10_sig,
            f_factors: vec![1.0_f64; 5 * 4 * m.sigma0_grid_b_asc.len() * 2].into(),
            scatter_l: vec![b10_s0, zero.clone(), zero.clone(), zero],
            chi_prompt: vec![0.0, 0.0],
            chi_delayed: vec![0.0, 0.0],
            nu_prompt: vec![0.0, 0.0],
            nu_delayed: vec![0.0, 0.0],
            decay_branching: DecayBranching {
                mode_id: vec![],
                target_zais: vec![],
                branching_ratios: vec![],
            },
            transmutation_branching: TransmutationBranching {
                rx_id: vec![],
                target_zais: vec![],
                isomeric_ratios: vec![],
            },
            fission_yields: FissionYields {
                incident_energies_ev: vec![],
                product_zais: vec![],
                indep_yields: vec![],
                cum_yields: vec![],
                sf_product_zais: vec![],
                sf_yields: vec![],
            },
        };
        let mut nucs = base.nuclides().to_vec();
        nucs.push(b10);
        let bundle = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            None,
            nucs,
        )
        .unwrap();

        let prov = BondarenkoXsProvider::new(&bundle);
        let dens = 0.01_f64;
        let xs = prov
            .evaluate_cell_macro_xs(0, &[50_100], &[dens], &[600.0], None)
            .unwrap();
        for (g, &sa_inf) in b10_a.iter().enumerate() {
            let expected_sa = dens * sa_inf;
            assert!(
                (xs.sig_a(0, g) - expected_sa).abs() < 1e-13,
                "group {g}: sig_a={} expected={expected_sa}",
                xs.sig_a(0, g)
            );
            let out_s = xs.sig_s0_cell(0).off_diag_column_sum(g);
            let rem = xs.sig_t(0, g) - xs.sig_s0_cell(0).diag_entry(g);
            assert!((rem - (xs.sig_a(0, g) + out_s)).abs() < 1e-12);
        }
    }

    #[test]
    fn flux_weighted_chi_beta_and_negative_elastic_diag_error() {
        let bundle = synthetic_test_bundle();
        let prov = BondarenkoXsProvider::new(&bundle);
        let xs_flat = prov
            .evaluate_cell_macro_xs_weighted(
                0,
                &[922_350],
                &[0.005],
                &[750.0],
                None,
                None,
            )
            .unwrap();
        let xs_weighted = prov
            .evaluate_cell_macro_xs_weighted(
                0,
                &[922_350],
                &[0.005],
                &[750.0],
                None,
                Some(&[10.0, 1.0]),
            )
            .unwrap();
        assert!((xs_weighted.chi(0, 0) - 1.0).abs() < 1e-14);
        assert_eq!(xs_weighted.state_nu_sig_f(), xs_flat.state_nu_sig_f());
        assert!(xs_weighted.beta_i(0, 0) > 0.0);

        let m = bundle.manifest().clone();
        let n_s0 = m.sigma0_grid_b_asc.len();
        let mut nucs = bundle.nuclides().to_vec();
        let mut ff = nucs[0].f_factors.to_vec();
        for it in 0..4 {
            for is in 0..n_s0 {
                let idx = ((3 * 4 + it) * n_s0 + is) * 2;
                ff[idx] = 10.0;
            }
        }
        nucs[0].f_factors = ff.into();
        let bad_bundle = NuclearDataBundle::try_new(
            m,
            bundle.inv_velocity_s_per_cm().to_vec(),
            bundle.escape_xs().clone(),
            bundle.decay_heat().clone(),
            None,
            nucs,
        )
        .unwrap();
        let bad_prov = BondarenkoXsProvider::new(&bad_bundle);
        let err = bad_prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.005], &[750.0], None)
            .unwrap_err();
        assert!(
            matches!(err, NeutronicsError::InvalidInput(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn p1_transport_mt101_excess_abs_n3n_and_input_validation() {
        let base = synthetic_test_bundle();
        let mut m = base.manifest().clone();
        m.rx_names.push("n3n".to_string());
        let ng = m.num_groups;
        let idx_t = m.rx_index("total").unwrap();
        let idx_a = m.rx_index("absorption").unwrap();
        let idx_n2n = m.rx_index("n2n").unwrap();
        let idx_n3n = m.rx_index("n3n").unwrap();
        let idx_ss_p1 = m.rx_ss_index("p1_transport").unwrap();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();

        let mut nuc = base.nuclides()[0].clone();
        // Add empty scatter_l[1] initially for 1 nuc; set n3n > 0 and extra absorption (MT=101 residual)
        let mut new_sig_inf = nuc.sigma_inf.clone();
        new_sig_inf.extend_from_slice(&[0.5, 0.0]); // n3n
        nuc.sigma_inf = new_sig_inf;
        // Adjust scatter_l0 diagonal so NJOY GROUPR closure + 2*n3n holds, plus 0.4 residual absorption in g=0
        nuc.sigma_inf[idx_a * ng] += 0.4;
        // Reclose scatter_l0 diagonal: sig_t - sig_a + n2n + 2*n3n - off_diag
        let off0 = nuc.scatter_l[0].off_diag_column_sum(0);
        let new_diag0 = nuc.sigma_inf[idx_t * ng] - nuc.sigma_inf[idx_a * ng]
            + nuc.sigma_inf[idx_n2n * ng]
            + 2.0 * nuc.sigma_inf[idx_n3n * ng]
            - off0;
        let p0 = u32_to_usize(nuc.scatter_l[0].indptr[0]);
        nuc.scatter_l[0].values[p0] = new_diag0;
        // Make scatter_l[1] anisotropic in group 0
        let ng_u32 = usize_to_u32(ng).unwrap();
        nuc.scatter_l[1] = CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr: vec![0, 1, 1],
            indices: vec![0],
            values: vec![1.0],
        };
        // Set p1_transport f_factor = 0.5 uniformly
        let mut ff = nuc.f_factors.to_vec();
        for it in 0..n_t {
            for is in 0..n_s0 {
                for g in 0..ng {
                    let idx = (((idx_ss_p1 * n_t) + it) * n_s0 + is) * ng + g;
                    ff[idx] = 0.5;
                }
            }
        }
        nuc.f_factors = ff.into();

        let bundle = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            None,
            vec![nuc.clone()],
        )
        .unwrap();
        let prov = BondarenkoXsProvider::new(&bundle);
        let xs = prov
            .evaluate_cell_macro_xs(0, &[nuc.zai], &[0.01], &[700.0], None)
            .unwrap();
        let expected_tr0 = 0.01 * 0.5 * (nuc.sigma_inf[idx_t * ng] - 1.0);
        assert!((xs.sig_tr(0, 0) - expected_tr0).abs() < 1e-13);

        // Input validation checks: duplicate ZAI, negative density, zero SPH, zero flux_weight
        assert!(
            prov.evaluate_cell_macro_xs(
                0,
                &[nuc.zai, nuc.zai],
                &[0.01, 0.01],
                &[700.0, 700.0],
                None
            )
            .is_err()
        );
        assert!(
            prov.evaluate_cell_macro_xs(0, &[nuc.zai], &[-0.01], &[700.0], None)
                .is_err()
        );
        assert!(
            prov.evaluate_cell_macro_xs(
                0,
                &[nuc.zai],
                &[0.01],
                &[700.0],
                Some(&[0.0, 1.0])
            )
            .is_err()
        );
        assert!(
            prov.evaluate_cell_macro_xs_weighted(
                0,
                &[nuc.zai],
                &[0.01],
                &[700.0],
                None,
                Some(&[0.0, 0.0])
            )
            .is_err()
        );
    }

    #[test]
    fn nalpha_dominant_nuclide_self_shields_absorption_with_total_factor() {
        let base = synthetic_test_bundle();
        let mut m = base.manifest().clone();
        m.nuclide_zais = vec![50_100];
        let ng = m.num_groups;
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();
        let idx_t = m.rx_index("total").unwrap();
        let idx_a = m.rx_index("absorption").unwrap();
        let idx_c = m.rx_index("capture").unwrap();
        let idx_f = m.rx_index("fission").unwrap();
        let idx_n2n = m.rx_index("n2n").unwrap();
        let idx_np = m.rx_index("np").unwrap();
        let idx_na = m.rx_index("nalpha").unwrap();
        let idx_nu_f = m.rx_index("nu_fission").unwrap();
        let idx_dest = m.rx_index("dest").unwrap();
        let idx_ss_t = m.rx_ss_index("total").unwrap();

        let mut nuc = base.nuclides()[0].clone();
        nuc.zai = 50_100;
        nuc.nu_prompt.fill(0.0);
        nuc.nu_delayed.fill(0.0);
        let n_rx = nuc.sigma_inf.len() / ng;
        nuc.sigma_inf.fill(0.0);
        nuc.sigma_inf.resize(n_rx * ng, 0.0);
        for g in 0..ng {
            nuc.sigma_inf[idx_t * ng + g] = 902.0;
            nuc.sigma_inf[idx_a * ng + g] = 900.0;
            nuc.sigma_inf[idx_na * ng + g] = 900.0;
            nuc.sigma_inf[idx_dest * ng + g] = 900.0;
            nuc.sigma_inf[idx_c * ng + g] = 0.0;
            nuc.sigma_inf[idx_f * ng + g] = 0.0;
            nuc.sigma_inf[idx_n2n * ng + g] = 0.0;
            nuc.sigma_inf[idx_np * ng + g] = 0.0;
            nuc.sigma_inf[idx_nu_f * ng + g] = 0.0;
        }
        let ng_u32 = usize_to_u32(ng).unwrap();
        nuc.scatter_l[0] = CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr: (0..=ng_u32).collect(),
            indices: (0..ng_u32).collect(),
            values: vec![2.0; ng],
        };
        let ft = 0.95_f64;
        let mut ff = nuc.f_factors.to_vec();
        for it in 0..n_t {
            for is in 0..n_s0 {
                for g in 0..ng {
                    let off = (((idx_ss_t * n_t) + it) * n_s0 + is) * ng + g;
                    ff[off] = ft;
                }
            }
        }
        nuc.f_factors = ff.into();
        let bundle = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            None,
            vec![nuc],
        )
        .unwrap();
        let prov = BondarenkoXsProvider::new(&bundle);
        let dens = 0.01_f64;
        let xs = prov
            .evaluate_cell_macro_xs(0, &[50_100], &[dens], &[700.0], None)
            .unwrap();
        assert!((xs.sig_t(0, 0) - dens * ft * 902.0).abs() < 1e-12);
        assert!((xs.sig_a(0, 0) - dens * ft * 900.0).abs() < 1e-12);
        assert!(xs.sig_s0_cell(0).diag_entry(0) >= 0.0);

        let micro = prov
            .evaluate_cell_shielded_micro_xs(0, &[50_100], &[dens], &[700.0], None)
            .unwrap();
        assert!((micro.sigma_nalpha[0] - ft * 900.0).abs() < 1e-12);
    }

    #[test]
    fn zero_d_fission_spectrum_prevents_thermal_fission_peak_dominating_fast_beta() {
        let base = synthetic_test_bundle();
        let mut m = base.manifest().clone();
        m.nuclide_zais = vec![922_380, 942_390];
        let ng = m.num_groups;
        assert_eq!(ng, 2);
        let idx_t = m.rx_index("total").unwrap();
        let idx_a = m.rx_index("absorption").unwrap();
        let idx_c = m.rx_index("capture").unwrap();
        let idx_f = m.rx_index("fission").unwrap();
        let idx_nu_f = m.rx_index("nu_fission").unwrap();

        // Fast-fissioning fertile isotope (high beta = 0.015, fissions only in group 0)
        // plus fissile isotope with a 500x thermal fission peak in group 1 (low beta = 0.002).
        // With minimal downscatter (fast spectrum: phi_0 >> phi_1), flat w_g=1 overweights the
        // thermal peak and drops beta toward 0.002, whereas 0D spectrum weighting recovers the
        // true fast-spectrum mixture beta near the group-0 fission ratio.
        let mut fertile = base.nuclides()[0].clone();
        fertile.zai = 922_380;
        fertile.sigma_inf[idx_t * ng] = 6.0;
        fertile.sigma_inf[idx_t * ng + 1] = 10.0;
        fertile.sigma_inf[idx_f * ng] = 0.5;
        fertile.sigma_inf[idx_f * ng + 1] = 0.0;
        fertile.sigma_inf[idx_c * ng] = 0.1;
        fertile.sigma_inf[idx_c * ng + 1] = 1.0;
        fertile.sigma_inf[idx_a * ng] = 0.6;
        fertile.sigma_inf[idx_a * ng + 1] = 1.0;
        fertile.sigma_inf[idx_nu_f * ng] = 1.4;
        fertile.sigma_inf[idx_nu_f * ng + 1] = 0.0;
        fertile.nu_prompt = vec![2.758; ng];
        fertile.nu_delayed = vec![0.042; ng * m.delayed_group_count];
        fertile.chi_prompt = vec![1.0, 0.0];
        fertile.scatter_l[0] = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![5.39, 0.01, 9.0],
        };

        let mut fissile = base.nuclides()[0].clone();
        fissile.zai = 942_390;
        fissile.sigma_inf[idx_t * ng] = 6.0;
        fissile.sigma_inf[idx_t * ng + 1] = 1010.0;
        fissile.sigma_inf[idx_f * ng] = 2.0;
        fissile.sigma_inf[idx_f * ng + 1] = 1000.0;
        fissile.sigma_inf[idx_c * ng] = 0.1;
        fissile.sigma_inf[idx_c * ng + 1] = 5.0;
        fissile.sigma_inf[idx_a * ng] = 2.1;
        fissile.sigma_inf[idx_a * ng + 1] = 1005.0;
        fissile.sigma_inf[idx_nu_f * ng] = 5.8;
        fissile.sigma_inf[idx_nu_f * ng + 1] = 2900.0;
        fissile.nu_prompt = vec![2.894; ng];
        fissile.nu_delayed = vec![0.006; ng * m.delayed_group_count];
        fissile.chi_prompt = vec![1.0, 0.0];
        fissile.scatter_l[0] = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![3.89, 0.01, 5.0],
        };

        let bundle = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            None,
            vec![fertile, fissile],
        )
        .unwrap();

        let zais = [922_380, 942_390];
        let dens = [0.007, 0.001];
        let temps = [900.0, 900.0];
        let flat = BondarenkoXsProvider::new(&bundle)
            .evaluate_cell_macro_xs(0, &zais, &dens, &temps, None)
            .unwrap();
        let fast_0d = BondarenkoXsProvider::new(&bundle)
            .with_0d_fission_spectrum()
            .evaluate_cell_macro_xs(0, &zais, &dens, &temps, None)
            .unwrap();

        let beta_flat: f64 = flat.state_beta_i().iter().sum();
        let beta_0d: f64 = fast_0d.state_beta_i().iter().sum();
        assert!(
            beta_flat < 0.003,
            "flat weighting should be dominated by thermal Pu peak (got {beta_flat:.5})"
        );
        assert!(
            beta_0d > 0.008,
            "0D fast-spectrum weighting must recover U-238 fast fission contribution (got {beta_0d:.5})"
        );
        // Macroscopic reaction cross sections remain bit-identical.
        assert_eq!(flat.state_sig_t(), fast_0d.state_sig_t());
        assert_eq!(flat.state_sig_a(), fast_0d.state_sig_a());
        assert_eq!(flat.state_nu_sig_f(), fast_0d.state_nu_sig_f());
    }

    #[test]
    fn region_nuclides_evaluation_and_fallback() {
        let base = synthetic_test_bundle();
        let mut m = base.manifest().clone();
        m.region_ids = vec!["reg0".to_string(), "reg1".to_string()];
        let ng = m.num_groups;
        let idx_t = m.rx_index("total").unwrap();
        let idx_a = m.rx_index("absorption").unwrap();
        let idx_c = m.rx_index("capture").unwrap();
        let idx_ss_t = m.rx_ss_index("total").unwrap();
        let idx_ss_el = m.rx_ss_index("elastic").unwrap();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();

        let global_nuc = base.nuclides()[0].clone();
        let mut reg0_nuc = global_nuc.clone();
        // Perturb region 0 total XS, P0 off-diagonal scatter, and total f-factors across s0
        reg0_nuc.sigma_inf[idx_t * ng] += 2.0;
        reg0_nuc.sigma_inf[idx_c * ng] += 0.5;
        reg0_nuc.sigma_inf[idx_a * ng] += 0.5;
        let mut ff = reg0_nuc.f_factors.to_vec();
        for it in 0..n_t {
            for is in 0..n_s0 {
                let off = (((idx_ss_t * n_t) + it) * n_s0 + is) * ng;
                ff[off] = 0.80 + 0.05 * atome_kernel::cast::usize_to_f64(is);
                let el_off = (((idx_ss_el * n_t) + it) * n_s0 + is) * ng;
                ff[el_off] = 0.90;
            }
        }
        reg0_nuc.f_factors = ff.into();
        reg0_nuc.scatter_l[0] = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![7.0, 2.5, 17.0],
        };

        let bundle = NuclearDataBundle::try_new(
            m,
            vec![1.0e-9, 5.0e-7, 1.0e-9, 5.0e-7],
            EscapeXsMetadata {
                bell_factor: 1.2,
                mean_chord_cm: vec![0.6, 0.6],
                dancoff: vec![0.35; 4],
                sigma_e_cm_inv: vec![1.15; 4],
            },
            base.decay_heat().clone(),
            None,
            vec![global_nuc],
        )
        .unwrap()
        .with_region_nuclides(vec![Some(vec![reg0_nuc]), None])
        .unwrap();

        let prov = BondarenkoXsProvider::new(&bundle);
        let mac0 = prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.01], &[700.0], None)
            .unwrap();
        let mac1 = prov
            .evaluate_cell_macro_xs(1, &[922_350], &[0.01], &[700.0], None)
            .unwrap();

        assert!(
            (mac0.sig_t(0, 0) - mac1.sig_t(0, 0)).abs() > 1.0e-3,
            "region 0 must evaluate regional nuclide tables rather than global"
        );
        // Region 1 is None -> exact match with bundle without region_nuclides
        let global_prov = BondarenkoXsProvider::new(&base);
        let mac_glob = global_prov
            .evaluate_cell_macro_xs(0, &[922_350], &[0.01], &[700.0], None)
            .unwrap();
        assert_eq!(mac1.state_sig_t(), mac_glob.state_sig_t());
        assert_eq!(mac1.state_sig_a(), mac_glob.state_sig_a());

        // interp_f_factor on a &NuclideData borrowed from bundle.nuclides_for_region(0)
        let f_reg0 = prov
            .interp_f_factor(&bundle.nuclides_for_region(0)[0], idx_ss_t, 0, 700.0, 250.0)
            .unwrap();
        let f_glob = prov
            .interp_f_factor(&bundle.nuclides()[0], idx_ss_t, 0, 700.0, 250.0)
            .unwrap();
        assert!((f_reg0 - f_glob).abs() > 1.0e-3);
    }
}
