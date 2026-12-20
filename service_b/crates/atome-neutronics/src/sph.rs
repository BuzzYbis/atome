// SPDX-License-Identifier: MIT

//! Whole-core coarse-mesh equivalence (`SPH`) for accelerating `Tri(k)` -> `Tri(1)` `NEM`.
//!
//! Calibrates per-`(region, group)` superhomogenization factors `mu_{r,g}` so a coarser
//! `Tri(1)` Trigonal-Z `NEM` model reproduces the reference `Tri(k)` (typically `Tri(2)`)
//! reaction rates and `k_eff`:
//! - `Sigma'_{x,r,g} = mu_{r,g} * Sigma_{x,r,g}` for `t, tr, t2, a, nu_f, kappa_f`;
//! - `Sigma'_{s0,r}(g' -> g) = mu_{r,g'} * Sigma_{s0,r}(g' -> g)` (source-group scaling);
//! - `D'_{0,r,g} = D_{0,r,g} / mu_{r,g}` and `D'_{2,r,g} = D_{2,r,g} / mu_{r,g}`.
//!
//! At convergence, `mu_{r,g} * Phi_{Tri1}(r, g) = Phi_{ref}(r, g)` preserves every region's
//! groupwise reaction rate and fission source while running on `4x` fewer radial nodes.

use atome_data::{CsrMatrixF64, MacroXsField};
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
    let mut sig_s0_cells = Vec::with_capacity(nc1);
    let mut s_dense = vec![0.0_f64; ng * ng];

    for iz in 0..nz {
        for sa in 0..n_hex {
            for sex in 0..6_usize {
                let c1 = prism_cell_index(iz, sa, sex, n_hex, 6).ok_or_else(|| {
                    NeutronicsError::InvalidInput("Tri(1) cell index overflow".to_owned())
                })?;
                s_dense.fill(0.0);
                let mut v_sum = 0.0_f64;
                for j in 0..children_per_sex {
                    let sub_k = sex * children_per_sex + j;
                    let ck = prism_cell_index(iz, sa, sub_k, n_hex, cph_k).ok_or_else(
                        || {
                            NeutronicsError::InvalidInput(
                                "Tri(k) cell index overflow".to_owned(),
                            )
                        },
                    )?;
                    let w = vols_k[ck];
                    v_sum += w;
                    for g in 0..ng {
                        let i1 = c1 * ng + g;
                        let ik = ck * ng + g;
                        sig_t[i1] += w * xs_k.sig_t[ik];
                        sig_tr[i1] += w * xs_k.sig_tr[ik];
                        sig_t2[i1] += w * xs_k.sig_t2[ik];
                        d0[i1] += w * xs_k.d0[ik];
                        d2[i1] += w * xs_k.d2[ik];
                        sig_a[i1] += w * xs_k.sig_a[ik];
                        nu_sig_f[i1] += w * xs_k.nu_sig_f[ik];
                        kappa_prompt_sig_f[i1] += w * xs_k.kappa_prompt_sig_f[ik];
                        kappa_decay_sig_f[i1] += w * xs_k.kappa_decay_sig_f[ik];
                        chi[i1] += w * xs_k.chi[ik];
                        chi_p[i1] += w * xs_k.chi_p[ik];
                        inv_vel[i1] += w * xs_k.inv_vel[ik];
                    }
                    for d in 0..idel {
                        beta_i[c1 * idel + d] += w * xs_k.beta_i[ck * idel + d];
                        for g in 0..ng {
                            chi_d[(c1 * idel + d) * ng + g] +=
                                w * xs_k.chi_d[(ck * idel + d) * ng + g];
                        }
                    }
                    let mat = &xs_k.sig_s0_cells[ck];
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
                    chi[i1] *= inv_v;
                    chi_p[i1] *= inv_v;
                    inv_vel[i1] *= inv_v;
                }
                for d in 0..idel {
                    beta_i[c1 * idel + d] *= inv_v;
                    for g in 0..ng {
                        chi_d[(c1 * idel + d) * ng + g] *= inv_v;
                    }
                }
                for v in &mut s_dense {
                    *v *= inv_v;
                }
                sig_s0_cells.push(dense_scatter_to_csr(&s_dense, ng)?);
            }
        }
    }

    Ok(MacroXsField {
        n_cells: nc1,
        n_groups: ng,
        delayed_groups: idel,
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
        sig_s0_cells,
    })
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

    let mut out = base_xs.clone();
    for (c, &r) in region_of_cell.iter().enumerate() {
        if r >= n_regions {
            return Err(NeutronicsError::InvalidInput(format!(
                "cell {c} region {r} >= n_regions {n_regions}"
            )));
        }
        let mu_r = &mu_rg[r * ng..(r + 1) * ng];
        for (g, &mu) in mu_r.iter().enumerate().take(ng) {
            let idx = c * ng + g;
            out.sig_t[idx] *= mu;
            out.sig_tr[idx] *= mu;
            out.sig_t2[idx] *= mu;
            // Scale D0/D2 by 1/mu so `D = c / Sigma_tr` stays exact under any transport convention.
            out.d0[idx] /= mu;
            out.d2[idx] /= mu;
            out.sig_a[idx] *= mu;
            out.nu_sig_f[idx] *= mu;
            out.kappa_prompt_sig_f[idx] *= mu;
            out.kappa_decay_sig_f[idx] *= mu;
        }
        let mat = &mut out.sig_s0_cells[c];
        for pos in 0..mat.values.len() {
            let src_g = u32_to_usize(mat.indices[pos]);
            mat.values[pos] *= mu_r[src_g];
        }
    }
    Ok(out)
}

/// Computes normalized per-`(region, group)` volume-integrated scalar flux `[n_regions * ng]`,
/// normalized to unit total fission source (falling back to unit total integrated flux if the
/// problem is non-fissile).
fn region_group_flux_integral(
    vols: &[f64],
    region_of_cell: &[usize],
    nu_sig_f: &[f64],
    cell_g_phi0: &[f64],
    n_regions: usize,
    ng: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_regions * ng];
    let mut fiss_tot = 0.0_f64;
    let mut phi_tot = 0.0_f64;
    for (c, (&v, &r)) in vols.iter().zip(region_of_cell).enumerate() {
        for g in 0..ng {
            let idx = c * ng + g;
            let iv = v * cell_g_phi0[idx];
            out[r * ng + g] += iv;
            fiss_tot += iv * nu_sig_f[idx];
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
        &ref_xs.nu_sig_f,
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
    let mut has_prev = vec![false; n_regions * ng];
    let mut warm: Option<NemWarmState> = None;
    let mut k_tri1 = ref_k;
    let mut dk_pcm = f64::INFINITY;
    let mut max_rel_flux_err = f64::INFINITY;
    let mut max_mu_delta = f64::INFINITY;
    let mut iters = 0_usize;
    let mut phi_buf = vec![0.0_f64; nc1 * ng];

    for it in 1..=cfg.max_iter {
        iters = it;
        let xs_sph = apply_region_sph_to_macro_xs(tri1_base_xs, tri1_regions, &mu_rg)?;
        let (sol, next_warm) = nem.solve_eigenvalue_warm(
            tri1_mesh,
            &xs_sph,
            tol,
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
            &xs_sph.nu_sig_f,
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
                let updated = (1.0 - cfg.damping) * mu_shape[idx]
                    + cfg.damping * (raw_target[idx] * t_norm);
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
        let fallback =
            (alpha_k * (ref_k / k_tri1).powf(0.5)).clamp(cfg.mu_min, cfg.mu_max);
        let next_alpha = if let Some((a_prev, dk_prev)) = prev_secant
            && (alpha_k - a_prev).abs() > 1.0e-10
        {
            let slope = (dk_pcm - dk_prev) / (alpha_k - a_prev);
            if slope.is_finite() && slope > 1.0 {
                (alpha_k - dk_pcm / slope).clamp(alpha_k * 0.9, alpha_k * 1.1)
            } else {
                fallback
            }
        } else {
            fallback
        };
        prev_secant = Some((alpha_k, dk_pcm));
        alpha_k = next_alpha.clamp(cfg.mu_min, cfg.mu_max);

        max_mu_delta = 0.0;
        for (idx, (&pr, &pt)) in phi_ref.iter().zip(&phi_t1).enumerate() {
            if frozen_mask[idx] || pr <= flux_floor || pt <= flux_floor {
                next_mu[idx] = 1.0;
                continue;
            }
            let cand = (alpha_k * mu_shape[idx]).clamp(cfg.mu_min, cfg.mu_max);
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
        if (dk_pcm.abs() <= cfg.tol_k_pcm && max_mu_delta <= cfg.tol_mu_rel)
            || it == cfg.max_iter
        {
            break;
        }
        mu_rg.copy_from_slice(&next_mu);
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
        let vacuum = BoundaryCond::Albedo(vec![0.0_f64; 2]);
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
            s_cells.push(dense_scatter_to_csr(&[0.0, 0.0, s01, 0.0], ng).expect("csr"));
        }
        let xs = MacroXsField {
            n_cells: nc,
            n_groups: ng,
            delayed_groups: 0,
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
            sig_s0_cells: s_cells,
        };
        (mesh, xs, regs3d)
    }

    #[test]
    fn unit_sph_factors_are_exact_identity() {
        let (_, xs, regs) = seven_hex_2g_fixture(HexSubdivision::Tri(1));
        let mu = vec![1.0_f64; 2 * xs.n_groups];
        let scaled =
            apply_region_sph_to_macro_xs(&xs, &regs, &mu).expect("apply unit mu");
        assert_eq!(scaled, xs);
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
