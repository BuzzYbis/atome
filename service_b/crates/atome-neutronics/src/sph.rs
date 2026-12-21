// SPDX-License-Identifier: MIT

//! Whole-core coarse-mesh equivalence (`SPH`) for accelerating `Tri(k)` -> `Tri(1)` `NEM`.
//!
//! Calibrates per-`(region, group)` superhomogenization factors `mu_{r,g}` so a coarser
//! `Tri(1)` Trigonal-Z `NEM` model reproduces the reference `Tri(k)` (typically `Tri(2)`)
//! reaction rates and `k_eff`:
//! - `Sigma'_{x,r,g} = mu_{r,g} * Sigma_{x,r,g}` for `t, tr, t2, a, nu_f, kappa_f`, and `inv_vel`;
//! - `Sigma'_{s0,r}(g' -> g) = mu_{r,g'} * Sigma_{s0,r}(g' -> g)` (source-group scaling);
//! - `D'_{0,r,g} = D_{0,r,g} / mu_{r,g}` and `D'_{2,r,g} = D_{2,r,g} / mu_{r,g}` (classical
//!   Hébert mesh-SPH convention so the global scalar closure `alpha_k` adjusts coarse leakage
//!   `D' B^2` monotonically to match `k_ref`; contrast with lattice cell-level Bondarenko SPH in
//!   `crate::xs`, which scales `D' = mu * D` / `Sigma_tr' = Sigma_tr / mu` per `ATOME-SPEC-01`
//!   Eq. 3.8 to preserve homogeneous internal currents `J = -D grad(mu phi)`).
//!
//! At convergence, `mu_{r,g} * Phi_{Tri1}(r, g) = Phi_{ref}(r, g)` preserves every region's
//! groupwise reaction rate, fission source, and transient prompt lifetime while running on `4x`
//! fewer radial nodes.

use std::collections::HashMap;
use std::sync::Arc;

use atome_data::{CsrMatrixF64, MacroXsArrays, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::hexgeom::prism_cell_index;
use atome_mesh::{GeometryEngine, HexSubdivision, HexZMesh};

use crate::NeutronicsError;
use crate::nem::{NemMeshSetup, NemWarmState, TrigonalNemSolver};
use atome_data::EigenTol;

// - constants section                                                                - //

/// Default flux threshold below which a `(region, group)` bin keeps `mu = 1.0`.
const MIN_SPH_FLUX: f64 = 1.0e-30;

// - structures section                                                               - //

/// Tuning parameters for fixed-point whole-core mesh-SPH calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSphConfig {
    /// Maximum number of `Tri(1)` fixed-point iterations.
    pub max_iter: usize,
    /// Eigenvalue convergence tolerance `|k_tri1 - k_ref|` in `pcm` (via reactivity `drho`).
    pub tol_k_pcm: f64,
    /// Relative factor update convergence tolerance `max |mu_next / mu_cur - 1|`.
    pub tol_mu_rel: f64,
    /// Under-relaxation damping factor `omega in (0, 1]`.
    pub damping: f64,
    /// Lower safety clamp applied to every `mu_{r,g}`.
    pub mu_min: f64,
    /// Upper safety clamp applied to every `mu_{r,g}`.
    pub mu_max: f64,
    /// Region indices frozen at `mu = 1.0` (e.g., optically thick exterior shields).
    pub frozen_regions: Vec<usize>,
}

impl Default for MeshSphConfig {
    // constructors
    fn default() -> Self {
        Self {
            max_iter: 20,
            tol_k_pcm: 0.5,
            tol_mu_rel: 1.0e-4,
            damping: 0.7,
            mu_min: 0.5,
            mu_max: 2.0,
            frozen_regions: Vec::new(),
        }
    }
}

/// Output of [`calibrate_tri1_mesh_sph`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshSphResult {
    /// Row-major `[region * n_groups + g]` equivalence factors `mu_{r,g}`.
    pub mu_rg: Vec<f64>,
    /// Number of distinct regions covered by `mu_rg`.
    pub n_regions: usize,
    /// Number of energy groups covered by `mu_rg`.
    pub n_groups: usize,
    /// Reference `Tri(k)` eigenvalue.
    pub k_ref: f64,
    /// Final converged `Tri(1)` + mesh-SPH eigenvalue.
    pub k_tri1: f64,
    /// Final reactivity difference `(1/k_ref - 1/k_tri1) * 1e5` `[pcm]`.
    pub dk_pcm: f64,
    /// Number of `Tri(1)` solves executed during calibration.
    pub iters: usize,
    /// Maximum relative `(region, group)` integrated flux error after the final solve.
    pub max_rel_flux_err: f64,
    /// Maximum relative change `|mu_next / mu_cur - 1|` on the last iteration.
    pub max_mu_delta: f64,
}

// - functions section                                                                - //

/// Validates that `cfg` parameters are finite and strictly positive with `mu_min <= mu_max`.
fn validate_sph_config(cfg: &MeshSphConfig) -> Result<(), NeutronicsError> {
    if cfg.max_iter == 0
        || !cfg.tol_k_pcm.is_finite()
        || cfg.tol_k_pcm < 0.0
        || !cfg.tol_mu_rel.is_finite()
        || cfg.tol_mu_rel < 0.0
        || !cfg.damping.is_finite()
        || cfg.damping <= 0.0
        || cfg.damping > 1.0
        || !cfg.mu_min.is_finite()
        || !cfg.mu_max.is_finite()
        || cfg.mu_min <= 0.0
        || cfg.mu_min > cfg.mu_max
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid MeshSphConfig: {cfg:?}"
        )));
    }
    Ok(())
}

/// Converts a dense row-major `[dst * ng + src]` matrix to CSR, dropping exact zeros.
fn dense_scatter_to_csr(
    dense: &[f64],
    ng: usize,
) -> Result<CsrMatrixF64, NeutronicsError> {
    let n_u32 = usize_to_u32(ng)?;
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for dst in 0..ng {
        for src in 0..ng {
            let v = dense[dst * ng + src];
            if v != 0.0 {
                indices.push(usize_to_u32(src)?);
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(values.len())?);
    }
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

/// Fission-rate-weighted (or volume-weighted fallback) spectrum normalization for one coarse sextant.
fn finalize_coarsened_chi(
    c1: usize,
    ng: usize,
    idel: usize,
    inv_v: f64,
    fiss_w_sum: f64,
    src_fiss: (&[f64], &[f64], &[f64]),
    dst_chi: (&mut [f64], &mut [f64], &mut [f64]),
) {
    let (chi_fiss, chi_p_fiss, chi_d_fiss) = src_fiss;
    let (chi, chi_p, chi_d) = dst_chi;
    for g in 0..ng {
        let i1 = c1 * ng + g;
        if fiss_w_sum > 0.0 {
            chi[i1] = chi_fiss[g] / fiss_w_sum;
            chi_p[i1] = chi_p_fiss[g] / fiss_w_sum;
        } else {
            chi[i1] *= inv_v;
            chi_p[i1] *= inv_v;
        }
    }
    for d in 0..idel {
        for g in 0..ng {
            let dst_i = (c1 * idel + d) * ng + g;
            if fiss_w_sum > 0.0 {
                chi_d[dst_i] = chi_d_fiss[d * ng + g] / fiss_w_sum;
            } else {
                chi_d[dst_i] *= inv_v;
            }
        }
    }
}

/// Returns `Some(cell_to_state)` when every `Tri(k)` sextant's `k^2` children share a single
/// state index in `xs_k`, enabling `O(n_cells)` remapping with zero averaging or duplication.
fn try_uniform_sextant_state_map(
    xs_k: &MacroXsField,
    nz: usize,
    n_hex: usize,
    cph_k: usize,
    children_per_sex: usize,
) -> Result<Option<Vec<u32>>, NeutronicsError> {
    let mut uniform_c2s = Vec::with_capacity(nz * n_hex * 6);
    for iz in 0..nz {
        for sa in 0..n_hex {
            for sex in 0..6_usize {
                let first_ck =
                    prism_cell_index(iz, sa, sex * children_per_sex, n_hex, cph_k)
                        .ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "Tri(k) cell index overflow".to_owned(),
                            )
                        })?;
                let s0 = xs_k.cell_to_state()[first_ck];
                for j in 1..children_per_sex {
                    let ck = prism_cell_index(
                        iz,
                        sa,
                        sex * children_per_sex + j,
                        n_hex,
                        cph_k,
                    )
                    .ok_or_else(|| {
                        NeutronicsError::InvalidInput(
                            "Tri(k) cell index overflow".to_owned(),
                        )
                    })?;
                    if xs_k.cell_to_state()[ck] != s0 {
                        return Ok(None);
                    }
                }
                uniform_c2s.push(s0);
            }
        }
    }
    Ok(Some(uniform_c2s))
}

/// Coarsens a `MacroXsField` defined on a `Tri(k)` `HexZMesh` to the matching `Tri(1)` mesh
/// by volume-weighted averaging over each sextant's `k^2` child triangles.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if mesh dimensions, subdivisions, or `xs_k`
/// lengths do not match.
#[allow(
    clippy::too_many_lines,
    reason = "volume-weighted collapse of all MacroXsField arrays including CSR scatter"
)]
pub fn coarsen_macro_xs_tri_k_to_tri1(
    tri_k_mesh: &HexZMesh,
    tri1_mesh: &HexZMesh,
    xs_k: &MacroXsField,
) -> Result<MacroXsField, NeutronicsError> {
    let k = match tri_k_mesh.base_2d().subdivision() {
        HexSubdivision::Tri(k) if k >= 1 => k,
        other => {
            return Err(NeutronicsError::InvalidInput(format!(
                "expected Tri(k) fine mesh, got {other:?}"
            )));
        }
    };
    if tri1_mesh.base_2d().subdivision() != HexSubdivision::Tri(1) {
        return Err(NeutronicsError::InvalidInput(
            "expected Tri(1) coarse mesh".to_owned(),
        ));
    }
    let nz = tri1_mesh.nz();
    if tri_k_mesh.nz() != nz {
        return Err(NeutronicsError::InvalidInput(format!(
            "axial layer mismatch: fine={} vs coarse={nz}",
            tri_k_mesh.nz()
        )));
    }
    let cph_k = tri_k_mesh.base_2d().cells_per_hex();
    let cph_1 = tri1_mesh.base_2d().cells_per_hex();
    if cph_1 != 6 || cph_k != 6 * k * k {
        return Err(NeutronicsError::InvalidInput(format!(
            "unexpected cells_per_hex: fine={cph_k}, coarse={cph_1}, k={k}"
        )));
    }
    let n_hex = tri1_mesh.num_cells() / (nz * cph_1);
    if tri_k_mesh.num_cells() != nz * n_hex * cph_k {
        return Err(NeutronicsError::InvalidInput(
            "fine/coarse assembly count mismatch".to_owned(),
        ));
    }
    if xs_k.n_cells != tri_k_mesh.num_cells() {
        return Err(NeutronicsError::InvalidInput(format!(
            "xs_k cell count {} != fine mesh {}",
            xs_k.n_cells,
            tri_k_mesh.num_cells()
        )));
    }
    if k == 1 {
        return Ok(xs_k.clone());
    }

    let ng = xs_k.n_groups;
    let idel = xs_k.delayed_groups;
    let nc1 = tri1_mesh.num_cells();
    let vols_k = tri_k_mesh.cell_volumes();
    let children_per_sex = k * k;

    if let Some(uniform_c2s) =
        try_uniform_sextant_state_map(xs_k, nz, n_hex, cph_k, children_per_sex)?
    {
        return xs_k
            .with_cell_to_state(uniform_c2s)
            .map_err(NeutronicsError::Data);
    }

    let mut sig_t = vec![0.0_f64; nc1 * ng];
    let mut sig_tr = vec![0.0_f64; nc1 * ng];
    let mut sig_t2 = vec![0.0_f64; nc1 * ng];
    let mut d0 = vec![0.0_f64; nc1 * ng];
    let mut d2 = vec![0.0_f64; nc1 * ng];
    let mut sig_a = vec![0.0_f64; nc1 * ng];
    let mut nu_sig_f = vec![0.0_f64; nc1 * ng];
    let mut kappa_prompt_sig_f = vec![0.0_f64; nc1 * ng];
    let mut kappa_decay_sig_f = vec![0.0_f64; nc1 * ng];
    let mut chi = vec![0.0_f64; nc1 * ng];
    let mut chi_p = vec![0.0_f64; nc1 * ng];
    let mut chi_d = vec![0.0_f64; nc1 * idel * ng];
    let mut beta_i = vec![0.0_f64; nc1 * idel];
    let mut inv_vel = vec![0.0_f64; nc1 * ng];
    let mut sig_s0 = Vec::with_capacity(nc1);
    let mut s_dense = vec![0.0_f64; ng * ng];

    for iz in 0..nz {
        for sa in 0..n_hex {
            for sex in 0..6_usize {
                let c1 = prism_cell_index(iz, sa, sex, n_hex, 6).ok_or_else(|| {
                    NeutronicsError::InvalidInput("Tri(1) cell index overflow".to_owned())
                })?;
                s_dense.fill(0.0);
                let mut v_sum = 0.0_f64;
                let mut fiss_w_sum = 0.0_f64;
                let mut chi_fiss = vec![0.0_f64; ng];
                let mut chi_p_fiss = vec![0.0_f64; ng];
                let mut chi_d_fiss = vec![0.0_f64; idel * ng];
                for j in 0..children_per_sex {
                    let sub_k = sex * children_per_sex + j;
                    let ck = prism_cell_index(iz, sa, sub_k, n_hex, cph_k).ok_or_else(
                        || {
                            NeutronicsError::InvalidInput(
                                "Tri(k) cell index overflow".to_owned(),
                            )
                        },
                    )?;
                    let sk = xs_k.state_of_cell(ck);
                    let w = vols_k[ck];
                    v_sum += w;
                    let mut nsf_sum_ck = 0.0_f64;
                    for g in 0..ng {
                        let i1 = c1 * ng + g;
                        let ik = sk * ng + g;
                        sig_t[i1] += w * xs_k.state_sig_t()[ik];
                        sig_tr[i1] += w * xs_k.state_sig_tr()[ik];
                        sig_t2[i1] += w * xs_k.state_sig_t2()[ik];
                        d0[i1] += w * xs_k.state_d0()[ik];
                        d2[i1] += w * xs_k.state_d2()[ik];
                        sig_a[i1] += w * xs_k.state_sig_a()[ik];
                        nu_sig_f[i1] += w * xs_k.state_nu_sig_f()[ik];
                        nsf_sum_ck += xs_k.state_nu_sig_f()[ik];
                        kappa_prompt_sig_f[i1] += w * xs_k.state_kappa_prompt_sig_f()[ik];
                        kappa_decay_sig_f[i1] += w * xs_k.state_kappa_decay_sig_f()[ik];
                        chi[i1] += w * xs_k.state_chi()[ik];
                        chi_p[i1] += w * xs_k.state_chi_p()[ik];
                        inv_vel[i1] += w * xs_k.state_inv_vel()[ik];
                    }
                    let wf = w * nsf_sum_ck;
                    if wf > 0.0 {
                        fiss_w_sum += wf;
                        for g in 0..ng {
                            let ik = sk * ng + g;
                            chi_fiss[g] += wf * xs_k.state_chi()[ik];
                            chi_p_fiss[g] += wf * xs_k.state_chi_p()[ik];
                        }
                        for d in 0..idel {
                            for g in 0..ng {
                                chi_d_fiss[d * ng + g] +=
                                    wf * xs_k.state_chi_d()[(sk * idel + d) * ng + g];
                            }
                        }
                    }
                    for d in 0..idel {
                        beta_i[c1 * idel + d] += w * xs_k.state_beta_i()[sk * idel + d];
                        for g in 0..ng {
                            chi_d[(c1 * idel + d) * ng + g] +=
                                w * xs_k.state_chi_d()[(sk * idel + d) * ng + g];
                        }
                    }
                    let mat = &xs_k.state_sig_s0()[sk];
                    for dst in 0..ng {
                        let start = u32_to_usize(mat.indptr[dst]);
                        let end = u32_to_usize(mat.indptr[dst + 1]);
                        for pos in start..end {
                            let src = u32_to_usize(mat.indices[pos]);
                            s_dense[dst * ng + src] += w * mat.values[pos];
                        }
                    }
                }
                if v_sum <= 0.0 || !v_sum.is_finite() {
                    return Err(NeutronicsError::InvalidInput(format!(
                        "non-positive sextant volume at iz={iz}, sa={sa}, sex={sex}"
                    )));
                }
                let inv_v = 1.0 / v_sum;
                for g in 0..ng {
                    let i1 = c1 * ng + g;
                    sig_t[i1] *= inv_v;
                    sig_tr[i1] *= inv_v;
                    sig_t2[i1] *= inv_v;
                    d0[i1] *= inv_v;
                    d2[i1] *= inv_v;
                    sig_a[i1] *= inv_v;
                    nu_sig_f[i1] *= inv_v;
                    kappa_prompt_sig_f[i1] *= inv_v;
                    kappa_decay_sig_f[i1] *= inv_v;
                    inv_vel[i1] *= inv_v;
                }
                for d in 0..idel {
                    beta_i[c1 * idel + d] *= inv_v;
                }
                finalize_coarsened_chi(
                    c1,
                    ng,
                    idel,
                    inv_v,
                    fiss_w_sum,
                    (&chi_fiss, &chi_p_fiss, &chi_d_fiss),
                    (&mut chi, &mut chi_p, &mut chi_d),
                );
                for v in &mut s_dense {
                    *v *= inv_v;
                }
                sig_s0.push(Arc::new(dense_scatter_to_csr(&s_dense, ng)?));
            }
        }
    }

    MacroXsField::from_cell_arrays(
        nc1,
        ng,
        idel,
        MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f,
            kappa_prompt_sig_f,
            kappa_decay_sig_f,
            chi,
            chi_p,
            chi_d,
            beta_i,
            inv_vel,
            sig_s0,
        },
    )
    .map_err(NeutronicsError::Data)
}

/// Applies per-`(region, group)` equivalence factors `mu_rg` (length `n_regions * n_groups`)
/// consistently to all macroscopic cross sections, diffusion coefficients, and scattering rows.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if slice lengths mismatch, any region index is
/// out of bounds, or any factor is non-finite or `<= 0`.
pub fn apply_region_sph_to_macro_xs(
    base_xs: &MacroXsField,
    region_of_cell: &[usize],
    mu_rg: &[f64],
) -> Result<MacroXsField, NeutronicsError> {
    let nc = base_xs.n_cells;
    let ng = base_xs.n_groups;
    if region_of_cell.len() != nc {
        return Err(NeutronicsError::InvalidInput(format!(
            "region_of_cell len {} != n_cells {nc}",
            region_of_cell.len()
        )));
    }
    if ng == 0 || !mu_rg.len().is_multiple_of(ng) || mu_rg.is_empty() {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid mu_rg length {} for n_groups {ng}",
            mu_rg.len()
        )));
    }
    let n_regions = mu_rg.len() / ng;
    for &mu in mu_rg {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "SPH factor must be finite and > 0, got {mu}"
            )));
        }
    }

    // Deduplicate `(base_state, region)` pairs so state-indexed compression is preserved.
    let mut pair_to_new: HashMap<(u32, usize), u32> = HashMap::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut new_c2s = Vec::with_capacity(nc);
    for (c, &r) in region_of_cell.iter().enumerate() {
        if r >= n_regions {
            return Err(NeutronicsError::InvalidInput(format!(
                "cell {c} region {r} >= n_regions {n_regions}"
            )));
        }
        let s_u32 = base_xs.cell_to_state()[c];
        let next = usize_to_u32(pairs.len())?;
        let new_s = *pair_to_new.entry((s_u32, r)).or_insert_with(|| {
            pairs.push((u32_to_usize(s_u32), r));
            next
        });
        new_c2s.push(new_s);
    }

    let idel = base_xs.delayed_groups;
    let mut states = Vec::with_capacity(pairs.len());
    for &(s_old, r) in &pairs {
        let mut st = base_xs.extract_state(s_old);
        let mu_r = &mu_rg[r * ng..(r + 1) * ng];
        for (g, &mu) in mu_r.iter().enumerate().take(ng) {
            st.sig_t[g] *= mu;
            st.sig_tr[g] *= mu;
            st.sig_t2[g] *= mu;
            // Scale D0/D2 by 1/mu so `D = c / Sigma_tr` stays exact under any transport convention.
            st.d0[g] /= mu;
            st.d2[g] /= mu;
            st.sig_a[g] *= mu;
            st.nu_sig_f[g] *= mu;
            st.kappa_prompt_sig_f[g] *= mu;
            st.kappa_decay_sig_f[g] *= mu;
            // Scale inverse neutron speed `1/v` by `mu` so transient kinetics stays consistent.
            st.inv_vel[g] *= mu;
        }
        let mat = Arc::make_mut(&mut st.sig_s0);
        for pos in 0..mat.values.len() {
            let src_g = u32_to_usize(mat.indices[pos]);
            mat.values[pos] *= mu_r[src_g];
        }
        states.push(st);
    }
    MacroXsField::from_states(new_c2s, ng, idel, &states).map_err(NeutronicsError::Data)
}

/// Computes normalized per-`(region, group)` volume-integrated scalar flux `[n_regions * ng]`,
/// normalized to unit total fission source (falling back to unit total integrated flux if the
/// problem is non-fissile).
fn region_group_flux_integral(
    vols: &[f64],
    region_of_cell: &[usize],
    xs: &MacroXsField,
    cell_g_phi0: &[f64],
    n_regions: usize,
    ng: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_regions * ng];
    let mut fiss_tot = 0.0_f64;
    let mut phi_tot = 0.0_f64;
    for (c, (&v, &r)) in vols.iter().zip(region_of_cell).enumerate() {
        let nsf_c = xs.cell_nu_sig_f(c);
        for (g, &nsf) in nsf_c.iter().enumerate().take(ng) {
            let idx = c * ng + g;
            let iv = v * cell_g_phi0[idx];
            out[r * ng + g] += iv;
            fiss_tot += iv * nsf;
            phi_tot += iv;
        }
    }
    let norm = if fiss_tot > MIN_SPH_FLUX {
        fiss_tot
    } else {
        phi_tot.max(MIN_SPH_FLUX)
    };
    let inv = 1.0 / norm;
    for slot in &mut out {
        *slot *= inv;
    }
    out
}

/// Calibrates whole-core per-`(region, group)` mesh-SPH factors `mu_{r,g}` on `tri1_mesh`
/// to reproduce the reference `k_ref` and region-group integrated scalar flux `ref_phi0`
/// from a finer `Tri(k)` model.
///
/// Reuses `NemMeshSetup` and `NemWarmState` across fixed-point iterations so successive
/// `Tri(1)` solves converge in a few nodal updates.
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation or any `Tri(1)` `NEM` solve fails.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "explicit reference geometry/flux, coarse mesh/XS, solver, tolerances, and decoupled SPH loop"
)]
pub fn calibrate_tri1_mesh_sph(
    ref_mesh: &HexZMesh,
    ref_xs: &MacroXsField,
    ref_regions: &[usize],
    ref_k: f64,
    ref_phi0: &[f64],
    tri1_mesh: &HexZMesh,
    tri1_base_xs: &MacroXsField,
    tri1_regions: &[usize],
    n_regions: usize,
    nem: &TrigonalNemSolver,
    tol: &EigenTol,
    cfg: &MeshSphConfig,
) -> Result<MeshSphResult, NeutronicsError> {
    validate_sph_config(cfg)?;
    let ng = tri1_base_xs.n_groups;
    if ref_xs.n_groups != ng
        || ref_regions.len() != ref_mesh.num_cells()
        || ref_phi0.len() != ref_mesh.num_cells() * ng
        || tri1_regions.len() != tri1_mesh.num_cells()
        || tri1_base_xs.n_cells != tri1_mesh.num_cells()
        || n_regions == 0
        || !ref_k.is_finite()
        || ref_k <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "calibrate_tri1_mesh_sph dimension or reference mismatch".to_owned(),
        ));
    }

    let phi_ref = region_group_flux_integral(
        ref_mesh.cell_volumes(),
        ref_regions,
        ref_xs,
        ref_phi0,
        n_regions,
        ng,
    );
    let phi_total: f64 = phi_ref.iter().copied().sum();
    let flux_floor = (phi_total * 1.0e-7).max(MIN_SPH_FLUX);
    let setup = NemMeshSetup::build(tri1_mesh)?;
    let vols_1 = tri1_mesh.cell_volumes();
    let nc1 = tri1_mesh.num_cells();

    // Decouple regional-spectral shape `mu_shape` (unit flux-weighted mean) from the single
    // global leakage scale `alpha_k` (`mu_rg = alpha_k * mu_shape`).
    let mut mu_shape = vec![1.0_f64; n_regions * ng];
    let mut alpha_k = 1.0_f64;
    let mut prev_secant: Option<(f64, f64)> = None;
    let mut mu_rg = vec![1.0_f64; n_regions * ng];
    let mut next_mu = vec![1.0_f64; n_regions * ng];
    let mut raw_target = vec![1.0_f64; n_regions * ng];
    let mut frozen_mask = vec![false; n_regions * ng];
    for &r in &cfg.frozen_regions {
        if r < n_regions {
            frozen_mask[r * ng..(r + 1) * ng].fill(true);
        }
    }
    let mut prev_mu = vec![1.0_f64; n_regions * ng];
    let mut prev_eff_pt = vec![0.0_f64; n_regions * ng];
    let mut prev_shape_step = vec![0.0_f64; n_regions * ng];
    let mut bin_damping = vec![cfg.damping; n_regions * ng];
    let mut has_prev = vec![false; n_regions * ng];
    let mut warm: Option<NemWarmState> = None;
    let mut k_tri1 = ref_k;
    let mut dk_pcm = f64::INFINITY;
    let mut max_rel_flux_err = f64::INFINITY;
    let mut max_mu_delta = f64::INFINITY;
    let mut iters = 0_usize;
    let mut converged = false;
    let mut phi_buf = vec![0.0_f64; nc1 * ng];

    // Keep inner NEM solves at least 10x tighter than the outer SPH targets so inner solver
    // noise never stalls `dk_pcm` or `max_mu_delta` above `cfg.tol_k_pcm` / `cfg.tol_mu_rel`.
    let inner_tol = EigenTol {
        k_tol: tol.k_tol.min((cfg.tol_k_pcm * 1.0e-6).max(1.0e-11)),
        flux_tol: tol.flux_tol.min((cfg.tol_mu_rel * 0.1).max(1.0e-10)),
        fiss_tol: tol.fiss_tol.min((cfg.tol_mu_rel * 0.1).max(1.0e-10)),
        inner_floor: tol.inner_floor.min(1.0e-11),
    };

    for it in 1..=cfg.max_iter {
        iters = it;
        let xs_sph = apply_region_sph_to_macro_xs(tri1_base_xs, tri1_regions, &mu_rg)?;
        let (sol, next_warm) = nem.solve_eigenvalue_warm(
            tri1_mesh,
            &xs_sph,
            &inner_tol,
            Some(&setup),
            warm.as_ref(),
            None,
        )?;
        k_tri1 = sol.keff;
        dk_pcm = (1.0 / ref_k - 1.0 / k_tri1) * 1.0e5;

        for c in 0..nc1 {
            for g in 0..ng {
                phi_buf[c * ng + g] = sol.nem_operator.scalar_flux_at(&sol.flux.0, g, c);
            }
        }
        let phi_t1 = region_group_flux_integral(
            vols_1,
            tri1_regions,
            &xs_sph,
            &phi_buf,
            n_regions,
            ng,
        );

        // 0. Auto-freeze bins exhibiting negative-Jacobian response `d(mu * Phi)/dmu < 0`
        //    (characteristic of optically thick source-free exterior shields at `mu * x / L > 1`).
        if it >= 2 {
            for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
                if frozen_mask[idx]
                    || pr <= flux_floor
                    || pt <= flux_floor
                    || !has_prev[idx]
                {
                    continue;
                }
                let eff_pt = mu_rg[idx] * pt;
                let d_mu = mu_rg[idx] - prev_mu[idx];
                let d_eff = eff_pt - prev_eff_pt[idx];
                if d_mu.abs() > 0.05 && d_eff * d_mu < 0.0 {
                    frozen_mask[idx] = true;
                    mu_shape[idx] = 1.0;
                    next_mu[idx] = 1.0;
                    tracing::debug!(
                        iter = it,
                        region = idx / ng,
                        group = idx % ng,
                        d_mu,
                        d_eff,
                        "auto-froze negative-Jacobian SPH bin at 1.0"
                    );
                }
            }
        }

        // 1. Reaction-rate shape update: normalize `pr / pt` to unit `Phi_ref`-weighted mean
        //    BEFORE damping so `mu_shape` never mixes with `alpha_k` scaling.
        max_rel_flux_err = 0.0;
        let mut w_sum = 0.0_f64;
        let mut wt_sum = 0.0_f64;
        for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
            if frozen_mask[idx] || pr <= flux_floor || pt <= flux_floor {
                raw_target[idx] = 1.0;
                continue;
            }
            let eff_pt = mu_rg[idx] * pt;
            prev_mu[idx] = mu_rg[idx];
            prev_eff_pt[idx] = eff_pt;
            has_prev[idx] = true;
            max_rel_flux_err = max_rel_flux_err.max((eff_pt / pr - 1.0).abs());
            let target = pr / pt;
            raw_target[idx] = target;
            w_sum += pr;
            wt_sum += pr * target;
        }
        if wt_sum > MIN_SPH_FLUX && w_sum > MIN_SPH_FLUX {
            let t_norm = w_sum / wt_sum;
            let mut damped_wt_sum = 0.0_f64;
            for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
                if frozen_mask[idx] || pr <= flux_floor || pt <= flux_floor {
                    mu_shape[idx] = 1.0;
                    continue;
                }
                let step = raw_target[idx] * t_norm - mu_shape[idx];
                let prev = prev_shape_step[idx];
                if prev * step < 0.0 {
                    // Sign flip: halve relaxation to damp oscillation.
                    bin_damping[idx] = (bin_damping[idx].min(cfg.damping) * 0.5).max(0.2);
                } else if prev != 0.0 {
                    let r = step.abs() / prev.abs();
                    if (0.5..=0.96).contains(&r) {
                        // Monotone slow contraction: damped Aitken acceleration.
                        let w_opt =
                            (0.75 * bin_damping[idx] / (1.0 - r)).clamp(cfg.damping, 3.0);
                        bin_damping[idx] =
                            (0.5 * bin_damping[idx] + 0.5 * w_opt).min(3.0);
                    }
                }
                prev_shape_step[idx] = step;
                let raw_shape = mu_shape[idx] + bin_damping[idx] * step;
                let bounded_shape = if raw_shape.is_finite() && raw_shape <= 0.0 {
                    cfg.mu_min
                } else {
                    raw_shape
                };
                let updated = atome_kernel::transport::clamp_sph_factor_f64(
                    bounded_shape,
                    cfg.mu_min,
                    cfg.mu_max,
                )?;
                mu_shape[idx] = updated;
                damped_wt_sum += pr * updated;
            }
            if damped_wt_sum > MIN_SPH_FLUX {
                let renorm = w_sum / damped_wt_sum;
                for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
                    if !frozen_mask[idx] && pr > flux_floor && pt > flux_floor {
                        mu_shape[idx] *= renorm;
                    }
                }
            }
        }

        // 2. Global leakage closure on `alpha_k`: raising alpha_k shrinks `D' = D / mu`,
        //    reducing leakage and raising `k_tri1` (so `dk_pcm` rises strictly with `alpha_k`).
        //    Fallback assumes ~30,000 pcm/unit leakage sensitivity when secant slope is noisy.
        let fallback = (alpha_k - dk_pcm / 3.0e4)
            .clamp(alpha_k * 0.9, alpha_k * 1.1)
            .clamp(cfg.mu_min, cfg.mu_max);
        let next_alpha = if let Some((a_prev, dk_prev)) = prev_secant
            && (alpha_k - a_prev).abs() > 1.0e-10
        {
            let slope = (dk_pcm - dk_prev) / (alpha_k - a_prev);
            if slope.is_finite() && slope > 100.0 {
                (alpha_k - dk_pcm / slope).clamp(alpha_k * 0.9, alpha_k * 1.1)
            } else {
                fallback
            }
        } else {
            fallback
        };
        prev_secant = Some((alpha_k, dk_pcm));
        let bounded_alpha = if next_alpha.is_finite() && next_alpha <= 0.0 {
            cfg.mu_min
        } else {
            next_alpha
        };
        alpha_k = atome_kernel::transport::clamp_sph_factor_f64(
            bounded_alpha,
            cfg.mu_min,
            cfg.mu_max,
        )?;

        max_mu_delta = 0.0;
        for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
            if frozen_mask[idx] || pr <= flux_floor || pt <= flux_floor {
                next_mu[idx] = 1.0;
                continue;
            }
            let cand = atome_kernel::transport::clamp_sph_factor_f64(
                alpha_k * mu_shape[idx],
                cfg.mu_min,
                cfg.mu_max,
            )?;
            max_mu_delta = max_mu_delta.max((cand / mu_rg[idx] - 1.0).abs());
            next_mu[idx] = cand;
        }
        warm = Some(next_warm);
        tracing::debug!(
            iter = it,
            k_ref = ref_k,
            k_tri1,
            dk_pcm,
            max_rel_flux_err,
            max_mu_delta,
            nodal_updates = sol.nodal_updates,
            "mesh-SPH iteration"
        );
        if dk_pcm.abs() <= cfg.tol_k_pcm && max_mu_delta <= cfg.tol_mu_rel {
            converged = true;
            break;
        }
        if it == cfg.max_iter {
            break;
        }
        mu_rg.copy_from_slice(&next_mu);
    }

    if !converged {
        return Err(NeutronicsError::NonConverged(format!(
            "mesh-SPH calibration did not converge in {} iterations (dk_pcm={dk_pcm:+.3}, max_mu_delta={max_mu_delta:.3e})",
            cfg.max_iter
        )));
    }

    Ok(MeshSphResult {
        mu_rg,
        n_regions,
        n_groups: ng,
        k_ref: ref_k,
        k_tri1,
        dk_pcm,
        iters,
        max_rel_flux_err,
        max_mu_delta,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nem::{TransverseLeakageOrder, TrigonalNemConfig};
    use crate::sp3::TransportMode;
    use atome_data::hex_ring_of;
    use atome_mesh::{BoundaryCond, Hex2dMesh, hex_ring_coords};

    /// Builds a heterogeneous 7-hex 2-group `HexZMesh` with `subdiv` (`Tri(1)` or `Tri(2)`).
    fn seven_hex_2g_fixture(
        subdiv: HexSubdivision,
    ) -> (HexZMesh, MacroXsField, Vec<usize>) {
        let coords = hex_ring_coords(1);
        let reg2d: Vec<usize> = coords
            .iter()
            .map(|c| usize::from(hex_ring_of(c.q, c.r) > 0))
            .collect();
        let vacuum = BoundaryCond::Vacuum;
        let b2d = Hex2dMesh::new(&coords, &reg2d, 18.0, subdiv, None, vacuum.clone())
            .expect("2d hex mesh");
        let z_edges = vec![0.0, 60.0, 120.0];
        let mut regs3d = Vec::new();
        for _iz in 0..2 {
            regs3d.extend_from_slice(b2d.cell_regions());
        }
        let mesh =
            HexZMesh::new(b2d, z_edges, Some(regs3d.clone()), vacuum).expect("hexz mesh");
        let nc = mesh.num_cells();
        let ng = 2;
        let mut sig_t = Vec::with_capacity(nc * ng);
        let mut sig_tr = Vec::with_capacity(nc * ng);
        let mut sig_t2 = Vec::with_capacity(nc * ng);
        let mut d0 = Vec::with_capacity(nc * ng);
        let mut d2 = Vec::with_capacity(nc * ng);
        let mut sig_a = Vec::with_capacity(nc * ng);
        let mut nu_sig_f = Vec::with_capacity(nc * ng);
        let mut k_p = Vec::with_capacity(nc * ng);
        let mut k_d = Vec::with_capacity(nc * ng);
        let mut chi = Vec::with_capacity(nc * ng);
        let mut s_cells = Vec::with_capacity(nc);
        for &r in &regs3d {
            // Region 0: higher-fission central hex (strong radial gradient vs ring 1).
            let (st, sa, nsf, s01) = if r == 0 {
                ([0.24, 0.34], [0.015, 0.045], [0.060, 0.120], 0.020)
            } else {
                ([0.22, 0.30], [0.010, 0.025], [0.032, 0.060], 0.015)
            };
            for g in 0..ng {
                sig_t.push(st[g]);
                sig_tr.push(st[g]);
                sig_t2.push(st[g]);
                d0.push(1.0 / (3.0 * st[g]));
                d2.push(9.0 / (35.0 * st[g]));
                sig_a.push(sa[g]);
                nu_sig_f.push(nsf[g]);
                k_p.push(nsf[g] * 1.0e-11);
                k_d.push(0.0);
                chi.push(if g == 0 { 1.0 } else { 0.0 });
            }
            s_cells.push(Arc::new(
                dense_scatter_to_csr(&[0.0, 0.0, s01, 0.0], ng).expect("csr"),
            ));
        }
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            0,
            MacroXsArrays {
                sig_t,
                sig_tr,
                sig_t2,
                d0,
                d2,
                sig_a,
                nu_sig_f,
                kappa_prompt_sig_f: k_p,
                kappa_decay_sig_f: k_d,
                chi_p: chi.clone(),
                chi,
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1.0e-8; nc * ng],
                sig_s0: s_cells,
            },
        )
        .unwrap();
        (mesh, xs, regs3d)
    }

    #[test]
    fn unit_sph_factors_are_exact_identity() {
        let (_, xs, regs) = seven_hex_2g_fixture(HexSubdivision::Tri(1));
        let mu = vec![1.0_f64; 2 * xs.n_groups];
        let scaled =
            apply_region_sph_to_macro_xs(&xs, &regs, &mu).expect("apply unit mu");
        assert_eq!(scaled, xs);
        let mu2 = vec![1.25_f64; 2 * xs.n_groups];
        let scaled2 =
            apply_region_sph_to_macro_xs(&xs, &regs, &mu2).expect("apply 1.25 mu");
        for (a, b) in scaled2.state_inv_vel().iter().zip(xs.state_inv_vel()) {
            assert!((a - 1.25 * b).abs() < 1.0e-22);
        }
    }

    #[test]
    fn mesh_sph_returns_non_converged_when_max_iter_exhausted() {
        let (mesh2, xs2, regs2) = seven_hex_2g_fixture(HexSubdivision::Tri(2));
        let (mesh1, _, regs1) = seven_hex_2g_fixture(HexSubdivision::Tri(1));
        let xs1 = coarsen_macro_xs_tri_k_to_tri1(&mesh2, &mesh1, &xs2).expect("coarsen");
        let nem = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            d_hat_tol: 1.0e-9,
            max_nodal_iters: 120,
            ..Default::default()
        });
        let tol = EigenTol::production();
        let ref_sol = nem.solve_eigenvalue(&mesh2, &xs2, &tol).expect("tri2 ref");
        let ng = xs2.n_groups;
        let mut ref_phi0 = vec![0.0_f64; mesh2.num_cells() * ng];
        for c in 0..mesh2.num_cells() {
            for g in 0..ng {
                ref_phi0[c * ng + g] =
                    ref_sol.nem_operator.scalar_flux_at(&ref_sol.flux.0, g, c);
            }
        }
        let cfg = MeshSphConfig {
            max_iter: 1,
            tol_k_pcm: 1.0e-9,
            tol_mu_rel: 1.0e-12,
            ..MeshSphConfig::default()
        };
        let err = calibrate_tri1_mesh_sph(
            &mesh2,
            &xs2,
            &regs2,
            ref_sol.keff,
            &ref_phi0,
            &mesh1,
            &xs1,
            &regs1,
            2,
            &nem,
            &tol,
            &cfg,
        );
        assert!(matches!(err, Err(NeutronicsError::NonConverged(_))));
    }

    #[test]
    fn seven_hex_2g_tri2_to_tri1_mesh_sph_matches_below_half_pcm() {
        let (mesh2, xs2, regs2) = seven_hex_2g_fixture(HexSubdivision::Tri(2));
        let (mesh1, xs1_direct, regs1) = seven_hex_2g_fixture(HexSubdivision::Tri(1));
        let xs1 = coarsen_macro_xs_tri_k_to_tri1(&mesh2, &mesh1, &xs2).expect("coarsen");
        assert_eq!(xs1.n_cells, xs1_direct.n_cells);

        let nem = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            d_hat_tol: 1.0e-9,
            max_nodal_iters: 120,
            ..Default::default()
        });
        let tol = EigenTol::production();
        let ref_sol = nem.solve_eigenvalue(&mesh2, &xs2, &tol).expect("tri2 ref");
        let ng = xs2.n_groups;
        let mut ref_phi0 = vec![0.0_f64; mesh2.num_cells() * ng];
        for c in 0..mesh2.num_cells() {
            for g in 0..ng {
                ref_phi0[c * ng + g] =
                    ref_sol.nem_operator.scalar_flux_at(&ref_sol.flux.0, g, c);
            }
        }
        let cfg = MeshSphConfig {
            max_iter: 40,
            tol_k_pcm: 0.5,
            tol_mu_rel: 1.0e-4,
            damping: 0.7,
            mu_min: 0.5,
            mu_max: 2.0,
            frozen_regions: Vec::new(),
        };
        let res = calibrate_tri1_mesh_sph(
            &mesh2,
            &xs2,
            &regs2,
            ref_sol.keff,
            &ref_phi0,
            &mesh1,
            &xs1,
            &regs1,
            2,
            &nem,
            &tol,
            &cfg,
        )
        .expect("mesh sph");
        let cold1 = nem.solve_eigenvalue(&mesh1, &xs1, &tol).expect("tri1 cold");
        assert!(
            res.dk_pcm.abs() < 0.5,
            "k_ref={:.6} k_cold1={:.6} ({:+.1}pcm) k_sph={:.6} ({:+.1}pcm) mu={:?} max_rel_flux_err={:.3e} iters={}",
            ref_sol.keff,
            cold1.keff,
            (1.0 / ref_sol.keff - 1.0 / cold1.keff) * 1.0e5,
            res.k_tri1,
            res.dk_pcm,
            res.mu_rg,
            res.max_rel_flux_err,
            res.iters
        );
    }

    #[test]
    fn frozen_regions_stay_unit_during_mesh_sph_calibration() {
        let (mesh2, xs2, regs2) = seven_hex_2g_fixture(HexSubdivision::Tri(2));
        let (mesh1, _, regs1) = seven_hex_2g_fixture(HexSubdivision::Tri(1));
        let xs1 = coarsen_macro_xs_tri_k_to_tri1(&mesh2, &mesh1, &xs2).expect("coarsen");
        let nem = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            d_hat_tol: 1.0e-9,
            max_nodal_iters: 120,
            ..Default::default()
        });
        let tol = EigenTol::production();
        let ref_sol = nem.solve_eigenvalue(&mesh2, &xs2, &tol).expect("tri2 ref");
        let ng = xs2.n_groups;
        let mut ref_phi0 = vec![0.0_f64; mesh2.num_cells() * ng];
        for c in 0..mesh2.num_cells() {
            for g in 0..ng {
                ref_phi0[c * ng + g] =
                    ref_sol.nem_operator.scalar_flux_at(&ref_sol.flux.0, g, c);
            }
        }
        let cfg = MeshSphConfig {
            frozen_regions: vec![1],
            ..MeshSphConfig::default()
        };
        let res = calibrate_tri1_mesh_sph(
            &mesh2,
            &xs2,
            &regs2,
            ref_sol.keff,
            &ref_phi0,
            &mesh1,
            &xs1,
            &regs1,
            2,
            &nem,
            &tol,
            &cfg,
        )
        .expect("mesh sph frozen");
        for g in 0..ng {
            assert!(
                (res.mu_rg[ng + g] - 1.0).abs() < 1.0e-15,
                "frozen region 1 group {g} drifted: {}",
                res.mu_rg[ng + g]
            );
        }
    }
}
