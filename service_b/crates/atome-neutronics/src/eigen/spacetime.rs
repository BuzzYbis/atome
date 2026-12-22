// SPDX-License-Identifier: MIT

//! Time-shifted space-time kinetics operators, shifted preconditioners, and 1G space-time CMFD.

use atome_kernel::bsr::find_bsr_entry;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use rayon::prelude::*;

use super::operator::{
    MultiGroupOperator, WithinGroupPrecond, compact_within, matvec_within,
    solve_within_with_precond_into_slice,
};
use crate::NeutronicsError;
use crate::krylov::{CompactSp3, PcgWorkspace, PrecondKind, dot};
use crate::sp3::{TransportMode, WithinGroupOperator};

// - structures section                                                               - //

/// Per-linear-solve precomputed group-major coefficient tables and zero-allocation scratch
/// buffers reused across every GMRES iteration in `solve_space_time_linear`.
pub struct SpaceTimeLinearCache {
    nc: usize,
    ng: usize,
    is_sp3: bool,
    include_phi2_dt: bool,
    gamma_t: f64,
    inv_k0: f64,
    /// Group-major `[g * nc + i]` effective fission spectrum `chi_eff` (eliminates strided `chi_d`).
    chi_eff_g: Vec<f64>,
    /// Cell-major `[i]` sum over groups `sum_g chi_eff(i, g)` (for `restrict_space_time_residual_row0`).
    chi_eff_tot: Vec<f64>,
    /// Group-major `[g * nc + i]` `gamma_t * V_ref[i] * inv_vel[i, g]` (empty when `gamma_t == 0`).
    time_w_g: Vec<f64>,
    /// Reusable scalar-flux buffer `[nc * ng]` (cell-major).
    phi_cell: Vec<f64>,
    /// Reusable cell fission-rate buffer `[nc]`.
    fiss_rate: Vec<f64>,
    /// Reusable within-group RHS scratch `[dof_g]`.
    group_rhs: Vec<f64>,
    /// Reusable within-group scratch vectors `[dof_g]` for `n_sweeps > 1`.
    tmp: Vec<f64>,
    corr: Vec<f64>,
}

// - functions section                                                                - //

impl MultiGroupOperator {
    /// Clones `self` with the time-shift `(gamma_t * V_ref[i] * inv_vel[i, g])` added to each
    /// group's `2x2` diagonal blocks (`[+w, -2w; -2w, +c22*w]`), leaving off-diagonals, scatter,
    /// and fission metadata untouched. Used by GPU space-time linear backends.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `self.mode != TransportSp3`, `gamma_t < 0`,
    /// or `volumes` mismatches `n_cells`.
    pub fn clone_time_shifted_sp3(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
    ) -> Result<Self, NeutronicsError> {
        if self.mode != TransportMode::TransportSp3
            || !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != self.n_cells
            || volumes.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(NeutronicsError::InvalidInput(
                "clone_time_shifted_sp3 requires TransportSp3, gamma_t >= 0, and positive volumes"
                    .to_string(),
            ));
        }
        let nc = self.n_cells;
        let ng = self.n_groups;
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let mut out = self.clone();
        out.adjoint = std::sync::OnceLock::new();
        out.preconds = std::sync::OnceLock::new();
        out.preconds_t = std::sync::OnceLock::new();
        if gamma_t > 0.0 {
            if self.inv_vel.len() != nc * ng {
                return Err(NeutronicsError::InvalidInput(
                    "clone_time_shifted_sp3 requires expanded inv_vel (full operator)"
                        .to_string(),
                ));
            }
            for g in 0..ng {
                match &mut out.within {
                    super::operator::WithinGroupStorage::Full { ops, compact } => {
                        if let Some(Some(cp)) = compact.get_mut(g) {
                            for (i, &vol) in volumes.iter().enumerate().take(nc) {
                                let w = gamma_t * vol * out.inv_vel[i * ng + g];
                                cp.diag[i][0] += w;
                                cp.diag[i][1] += -2.0 * w;
                                cp.diag[i][2] += -2.0 * w;
                                cp.diag[i][3] += c22 * w;
                            }
                        }
                        if let Some(WithinGroupOperator::Sp3(bsr)) = ops.get_mut(g) {
                            for (i, &vol) in volumes.iter().enumerate().take(nc) {
                                let w = gamma_t * vol * out.inv_vel[i * ng + g];
                                let col_u32 = usize_to_u32(i)?;
                                let k = find_bsr_entry(
                                    &bsr.indptr,
                                    &bsr.indices,
                                    i,
                                    col_u32,
                                )
                                .ok_or_else(|| {
                                    NeutronicsError::InvalidInput(format!(
                                        "missing BSR diagonal ({i},{i}) in clone_time_shifted_sp3"
                                    ))
                                })?;
                                bsr.blocks[k][0] += w;
                                bsr.blocks[k][1] += -2.0 * w;
                                bsr.blocks[k][2] += -2.0 * w;
                                bsr.blocks[k][3] += c22 * w;
                            }
                        }
                    }
                    super::operator::WithinGroupStorage::SteadyCompact(cs) => {
                        if let Some(cp) = cs.get_mut(g) {
                            for (i, &vol) in volumes.iter().enumerate().take(nc) {
                                let w = gamma_t * vol * out.inv_vel[i * ng + g];
                                cp.diag[i][0] += w;
                                cp.diag[i][1] += -2.0 * w;
                                cp.diag[i][2] += -2.0 * w;
                                cp.diag[i][3] += c22 * w;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Computes cell-major effective fission spectrum `chi_eff[i * G + g]` and scaled
    /// `prod[i * G + g] = inv_k0 * nu_sig_f[i * G + g]` matching `apply_space_time_a_cached`
    /// and GPU `cmfd_fission_f64`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `w1.len() != self.delayed_groups`.
    pub fn space_time_fission_tables(
        &self,
        inv_k0: f64,
        w1: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
        let (nc, ng, i_del) = (self.n_cells, self.n_groups, self.delayed_groups);
        if w1.len() != i_del {
            return Err(NeutronicsError::InvalidInput(
                "space_time_fission_tables w1 length mismatch".to_string(),
            ));
        }
        let mut prod = vec![0.0_f64; nc * ng];
        let mut emit = vec![0.0_f64; nc * ng];
        for i in 0..nc {
            let b_base = i * i_del;
            let beta_tot: f64 = self.beta_i[b_base..b_base + i_del].iter().sum();
            let base = i * ng;
            for g in 0..ng {
                let mut del_em = 0.0_f64;
                for (d, &wd) in w1.iter().enumerate() {
                    del_em += wd
                        * self.beta_i[b_base + d]
                        * self.chi_d[(i * i_del + d) * ng + g];
                }
                emit[base + g] = (1.0 - beta_tot) * self.chi_p[base + g] + del_em;
                prod[base + g] = inv_k0 * self.nu_sig_f[base + g];
            }
        }
        Ok((prod, emit))
    }

    /// Builds a [`SpaceTimeLinearCache`] once per space-time linear solve (reused across all
    /// GMRES matvecs, preconditioner sweeps, and coarse-residual restrictions).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on length mismatch or invalid `gamma_t`.
    pub fn build_space_time_linear_cache(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        n_sweeps: usize,
    ) -> Result<SpaceTimeLinearCache, NeutronicsError> {
        let (nc, ng, dof_g) = (self.n_cells, self.n_groups, self.dof_per_group());
        if !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != nc
            || w1.len() != self.delayed_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "build_space_time_linear_cache dimension or parameter mismatch"
                    .to_string(),
            ));
        }
        let i_del = self.delayed_groups;
        let mut chi_eff_g = vec![0.0_f64; ng * nc];
        let mut chi_eff_tot = vec![0.0_f64; nc];
        for (i, tot_out) in chi_eff_tot.iter_mut().enumerate().take(nc) {
            let b_base = i * i_del;
            let beta_tot: f64 = self.beta_i[b_base..b_base + i_del].iter().sum();
            let base = i * ng;
            let mut sum = 0.0_f64;
            for g in 0..ng {
                let mut del_em = 0.0_f64;
                for (d, &wd) in w1.iter().enumerate() {
                    del_em += wd
                        * self.beta_i[b_base + d]
                        * self.chi_d[(i * i_del + d) * ng + g];
                }
                let ce = (1.0 - beta_tot) * self.chi_p[base + g] + del_em;
                chi_eff_g[g * nc + i] = ce;
                sum += ce;
            }
            *tot_out = sum;
        }
        let time_w_g = if gamma_t > 0.0 {
            let mut tw = vec![0.0_f64; ng * nc];
            for g in 0..ng {
                let row = &mut tw[g * nc..(g + 1) * nc];
                for (i, out) in row.iter_mut().enumerate().take(nc) {
                    *out = gamma_t * volumes[i] * self.inv_vel[i * ng + g];
                }
            }
            tw
        } else {
            Vec::new()
        };
        let extra = if n_sweeps > 1 { dof_g } else { 0 };
        Ok(SpaceTimeLinearCache {
            nc,
            ng,
            is_sp3: self.mode == TransportMode::TransportSp3,
            include_phi2_dt,
            gamma_t,
            inv_k0,
            chi_eff_g,
            chi_eff_tot,
            time_w_g,
            phi_cell: vec![0.0_f64; nc * ng],
            fiss_rate: vec![0.0_f64; nc],
            group_rhs: vec![0.0_f64; dof_g],
            tmp: vec![0.0_f64; extra],
            corr: vec![0.0_f64; extra],
        })
    }

    /// Zero-allocation group-outer parallel restriction of the 1-group cell-wise row-0 residual
    /// `b_c[i] = sum_g (r - (gamma_t V_ref^{-1} + M - F_tr) y)_{i, g, 0}` using `cache`.
    ///
    /// Replaces cell-outer BSR jumps across 33 groups with sequential group-major streaming.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on vector-length mismatch with `total_dof`.
    pub fn restrict_space_time_residual_row0_cached(
        &self,
        cache: &mut SpaceTimeLinearCache,
        r: &[f64],
        y: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let (nc, ng, dof_g, total) =
            (cache.nc, cache.ng, self.dof_per_group(), self.total_dof());
        if r.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "restrict_space_time_residual_row0_cached dimension mismatch".to_string(),
            ));
        }
        let is_sp3 = cache.is_sp3;
        let inv_k0 = cache.inv_k0;
        let has_time = cache.gamma_t > 0.0;
        let has_scat = !self.scat_flat.is_empty();
        // Fill cell-major scalar flux into cache.phi_cell.
        if is_sp3 {
            cache
                .phi_cell
                .par_chunks_mut(ng)
                .enumerate()
                .for_each(|(i, dst)| {
                    for (g, out) in dst.iter_mut().enumerate().take(ng) {
                        let off = g * dof_g + 2 * i;
                        *out = y[off] - 2.0 * y[off + 1];
                    }
                });
        } else {
            cache
                .phi_cell
                .par_chunks_mut(ng)
                .enumerate()
                .for_each(|(i, dst)| {
                    for (g, out) in dst.iter_mut().enumerate().take(ng) {
                        *out = y[g * dof_g + i];
                    }
                });
        }
        let wg_ops = self
            .within
            .full_ops("restrict_space_time_residual_row0_cached")?;
        let phi_cell = &cache.phi_cell;
        // Group-outer parallel streaming over wg_ops[g], r_g, and y_g.
        let group_contribs: Vec<Vec<f64>> = (0..ng)
            .into_par_iter()
            .map(|g| {
                let g_off = g * dof_g;
                let r_g = &r[g_off..g_off + dof_g];
                let y_g = &y[g_off..g_off + dof_g];
                let tw_g = if has_time {
                    &cache.time_w_g[g * nc..(g + 1) * nc]
                } else {
                    &[]
                };
                let mut acc_g = vec![0.0_f64; nc];
                match &wg_ops[g] {
                    WithinGroupOperator::Sp3(bsr) => {
                        for (i, out) in acc_g.iter_mut().enumerate().take(nc) {
                            let (s, e) = csr_row_range(&bsr.indptr, i);
                            let mut l0 = 0.0_f64;
                            for k in s..e {
                                let col = u32_to_usize(bsr.indices[k]);
                                let blk = bsr.blocks[k];
                                l0 += blk[0] * y_g[2 * col] + blk[1] * y_g[2 * col + 1];
                            }
                            let mut v = r_g[2 * i] - l0;
                            if has_time {
                                v -= tw_g[i] * phi_cell[i * ng + g];
                            }
                            *out = v;
                        }
                    }
                    WithinGroupOperator::P1(csr) => {
                        for (i, out) in acc_g.iter_mut().enumerate().take(nc) {
                            let (s, e) = csr_row_range(&csr.indptr, i);
                            let mut l0 = 0.0_f64;
                            for k in s..e {
                                l0 += csr.values[k] * y_g[u32_to_usize(csr.indices[k])];
                            }
                            let mut v = r_g[i] - l0;
                            if has_time {
                                v -= tw_g[i] * phi_cell[i * ng + g];
                            }
                            *out = v;
                        }
                    }
                }
                acc_g
            })
            .collect();

        // Deterministic cell-parallel reduction adding fission + off-diagonal scatter once.
        let out: Vec<f64> = (0..nc)
            .into_par_iter()
            .map(|i| {
                let vol = self.cell_volumes[i];
                let base = i * ng;
                let p_i = &phi_cell[base..base + ng];
                let fiss_sum: f64 = self.nu_sig_f[base..base + ng]
                    .iter()
                    .zip(p_i)
                    .map(|(&nsf, &pg)| nsf * pg)
                    .sum();
                let mut res_i = cache.chi_eff_tot[i] * fiss_sum * inv_k0 * vol;
                for (g, contrib_g) in group_contribs.iter().enumerate() {
                    let mut scat = 0.0_f64;
                    if has_scat {
                        let (others, vals) = self.scat_flat.row(i, g, ng);
                        for (&o, &v) in others.iter().zip(vals) {
                            scat += v * p_i[u32_to_usize(o)];
                        }
                    }
                    res_i += contrib_g[i] + vol * scat;
                }
                res_i
            })
            .collect();
        Ok(out)
    }

    /// Zero-allocation space-time matvec `y = (gamma_t V_ref^{-1} + M - F_tr) x` using precomputed
    /// group-major `chi_eff` and `time_w_g` inside `cache`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x` or `y` mismatches `total_dof`.
    pub fn apply_space_time_a_cached(
        &self,
        cache: &mut SpaceTimeLinearCache,
        x: &[f64],
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let (nc, ng, dof_g, total) =
            (cache.nc, cache.ng, self.dof_per_group(), self.total_dof());
        if x.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_space_time_a_cached dimension mismatch".to_string(),
            ));
        }
        let is_sp3 = cache.is_sp3;
        let has_time = cache.gamma_t > 0.0;
        let inv_k0 = cache.inv_k0;
        let has_scat = !self.scat_flat.is_empty();
        // Fill cell-major scalar flux into cache.phi_cell.
        if is_sp3 {
            cache
                .phi_cell
                .par_chunks_mut(ng)
                .enumerate()
                .for_each(|(i, dst)| {
                    for (g, out) in dst.iter_mut().enumerate().take(ng) {
                        let off = g * dof_g + 2 * i;
                        *out = x[off] - 2.0 * x[off + 1];
                    }
                });
        } else {
            cache
                .phi_cell
                .par_chunks_mut(ng)
                .enumerate()
                .for_each(|(i, dst)| {
                    for (g, out) in dst.iter_mut().enumerate().take(ng) {
                        *out = x[g * dof_g + i];
                    }
                });
        }
        let phi_cell = &cache.phi_cell;
        cache
            .fiss_rate
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                let base = i * ng;
                let s: f64 = self.nu_sig_f[base..base + ng]
                    .iter()
                    .zip(&phi_cell[base..base + ng])
                    .map(|(&nsf, &pg)| nsf * pg)
                    .sum();
                *out = s * inv_k0 * self.cell_volumes[i];
            });
        let fiss_rate = &cache.fiss_rate;
        let c22 = if cache.include_phi2_dt { 9.0 } else { 4.0 };
        let chi_eff_g = &cache.chi_eff_g;
        let time_w_g = &cache.time_w_g;

        let eval_group = |g: usize, y_g: &mut [f64]| {
            let s = g * dof_g;
            let x_g = &x[s..s + dof_g];
            self.within.matvec_group(g, x_g, y_g);
            let ce_g = &chi_eff_g[g * nc..(g + 1) * nc];
            let tw_g = if has_time {
                &time_w_g[g * nc..(g + 1) * nc]
            } else {
                &[]
            };
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                if has_time {
                    let w = tw_g[i];
                    if is_sp3 {
                        let p0h = x_g[2 * i];
                        let p2 = x_g[2 * i + 1];
                        y_g[2 * i] += w * (p0h - 2.0 * p2);
                        y_g[2 * i + 1] += w * (-2.0 * p0h + c22 * p2);
                    } else {
                        y_g[i] += w * x_g[i];
                    }
                }
                let mut src = 0.0_f64;
                if has_scat {
                    let (others, vals) = self.scat_flat.row(i, g, ng);
                    if !others.is_empty() {
                        let p_i = &phi_cell[i * ng..(i + 1) * ng];
                        let mut scat = 0.0_f64;
                        for (&o, &v) in others.iter().zip(vals) {
                            scat += v * p_i[u32_to_usize(o)];
                        }
                        src += vol * scat;
                    }
                }
                let fr = fiss_rate[i];
                if fr != 0.0 {
                    src += ce_g[i] * fr;
                }
                if src != 0.0 {
                    if is_sp3 {
                        y_g[2 * i] -= src;
                        y_g[2 * i + 1] += 2.0 * src;
                    } else {
                        y_g[i] -= src;
                    }
                }
            }
        };
        if ng >= 4 && nc >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, y_g)| eval_group(g, y_g));
        } else {
            for (g, y_g) in y.chunks_mut(dof_g).enumerate() {
                eval_group(g, y_g);
            }
        }
        Ok(())
    }

    /// Zero-allocation cached variant of [`Self::apply_time_shifted_m_precond_into`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on vector or sweep-count mismatch.
    pub fn apply_time_shifted_m_precond_cached(
        &self,
        precond: &TimeShiftedMPrecond,
        cache: &mut SpaceTimeLinearCache,
        rhs: &[f64],
        n_sweeps: usize,
        x_out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if precond.within_group.len() != ng
            || rhs.len() != total
            || x_out.len() != total
            || n_sweeps == 0
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond_cached dimension mismatch".to_string(),
            ));
        }
        if self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond_cached requires downscatter-only operator"
                    .to_string(),
            ));
        }
        x_out.fill(0.0);
        if n_sweeps > 1 && cache.tmp.len() < dof_g {
            cache.tmp.resize(dof_g, 0.0);
            cache.corr.resize(dof_g, 0.0);
        }
        for g in 0..ng {
            let g_off = g * dof_g;
            cache.group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
            self.accumulate_in_scatter_rhs_cell_cache(
                &self.scat_flat,
                g,
                &cache.phi_cell,
                &mut cache.group_rhs,
            );
            let x_g = &mut x_out[g_off..g_off + dof_g];
            precond.preconds[g].apply(&cache.group_rhs, x_g);
            for _ in 1..n_sweeps {
                matvec_within(
                    &precond.within_group[g],
                    precond.compact[g].as_ref(),
                    x_g,
                    &mut cache.tmp,
                );
                for (ti, &bi) in cache.tmp.iter_mut().zip(cache.group_rhs.iter()) {
                    *ti = bi - *ti;
                }
                precond.preconds[g].apply(&cache.tmp, &mut cache.corr);
                for (xi, &ci) in x_g.iter_mut().zip(cache.corr.iter()) {
                    *xi += ci;
                }
            }
            if g + 1 < ng {
                self.update_phi0_cell_group(x_g, g, &mut cache.phi_cell);
            }
        }
        Ok(())
    }

    /// Fused allocation-minimal space-time matrix-vector product:
    /// `y = (gamma_t V_ref^{-1} + M - F_tr) x`.
    ///
    /// Computes `within_group`, `gamma_t V_ref^{-1}`, off-diagonal scatter, and transient fission
    /// into a single `y` vector (sharing one scalar-flux scratch buffer and parallelizing across
    /// energy groups), avoiding two extra `O(N*G)` allocations and passes per GMRES iteration.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or invalid `gamma_t` / `w1`.
    #[allow(
        clippy::too_many_arguments,
        reason = "in-place space-time operator y = (gamma_t V^-1 + M - F_eff) x"
    )]
    pub(crate) fn apply_space_time_a_into(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        x: &[f64],
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let (nc, ng, dof_g, total) = (
            self.n_cells,
            self.n_groups,
            self.dof_per_group(),
            self.total_dof(),
        );
        if !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != nc
            || w1.len() != self.delayed_groups
            || x.len() != total
            || y.len() != total
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_space_time_a dimension or parameter mismatch".to_string(),
            ));
        }
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let i_del = self.delayed_groups;
        let phi_cell = self.scalar_flux_cell_major(x);
        let cell_fiss = |i: usize| -> f64 {
            let base = i * ng;
            let s: f64 = self.nu_sig_f[base..base + ng]
                .iter()
                .zip(&phi_cell[base..base + ng])
                .map(|(&nsf, &pg)| nsf * pg)
                .sum();
            s * inv_k0 * self.cell_volumes[i]
        };
        let fiss_rate: Vec<f64> = if nc >= 512 {
            (0..nc).into_par_iter().map(cell_fiss).collect()
        } else {
            (0..nc).map(cell_fiss).collect()
        };

        let eval_group = |g: usize, y_g: &mut [f64]| {
            let s = g * dof_g;
            let x_g = &x[s..s + dof_g];
            self.within.matvec_group(g, x_g, y_g);
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                if gamma_t > 0.0 {
                    let w = gamma_t * volumes[i] * self.inv_vel[i * ng + g];
                    if is_sp3 {
                        let p0h = x_g[2 * i];
                        let p2 = x_g[2 * i + 1];
                        y_g[2 * i] += w * (p0h - 2.0 * p2);
                        y_g[2 * i + 1] += w * (-2.0 * p0h + c22 * p2);
                    } else {
                        y_g[i] += w * x_g[i];
                    }
                }
                let mut src = 0.0_f64;
                if !self.scat_flat.is_empty() {
                    let (others, vals) = self.scat_flat.row(i, g, ng);
                    if !others.is_empty() {
                        let p_i = &phi_cell[i * ng..(i + 1) * ng];
                        let mut scat = 0.0_f64;
                        for (&o, &v) in others.iter().zip(vals) {
                            scat += v * p_i[u32_to_usize(o)];
                        }
                        src += vol * scat;
                    }
                }
                let fr = fiss_rate[i];
                if fr != 0.0 {
                    let b_base = i * i_del;
                    let mut beta_tot = 0.0_f64;
                    let mut del_em = 0.0_f64;
                    for (d, &wd) in w1.iter().enumerate() {
                        let bd = self.beta_i[b_base + d];
                        beta_tot += bd;
                        del_em += wd * bd * self.chi_d[(i * i_del + d) * ng + g];
                    }
                    let chi_eff = (1.0 - beta_tot) * self.chi_p[i * ng + g] + del_em;
                    src += chi_eff * fr;
                }
                if src != 0.0 {
                    if is_sp3 {
                        y_g[2 * i] -= src;
                        y_g[2 * i + 1] += 2.0 * src;
                    } else {
                        y_g[i] -= src;
                    }
                }
            }
        };
        if ng >= 4 && nc >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, y_g)| eval_group(g, y_g));
        } else {
            for (g, y_g) in y.chunks_mut(dof_g).enumerate() {
                eval_group(g, y_g);
            }
        }
        Ok(())
    }

    /// Evaluates `y = (gamma_t V_ref^{-1} + M - F_eff) x` for implicit space-time neutronics.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on dimension or parameter mismatch.
    #[allow(
        clippy::too_many_arguments,
        reason = "public space-time operator wrapper delegating to apply_space_time_a_into"
    )]
    pub fn apply_space_time_a(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let mut y = vec![0.0_f64; self.total_dof()];
        self.apply_space_time_a_into(
            gamma_t,
            volumes,
            include_phi2_dt,
            inv_k0,
            w1,
            x,
            &mut y,
        )?;
        Ok(y)
    }

    /// Evaluates `y = (gamma_t V_ref^{-1} + M) x` for time-shifted implicit neutron solves.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or negative/non-finite `gamma_t`.
    pub fn apply_time_shifted_m(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        if !gamma_t.is_finite() || gamma_t < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid time-shift coefficient gamma_t={gamma_t}"
            )));
        }
        let mut y = self.apply_m(x)?;
        if gamma_t > 0.0 {
            let vx = self.apply_v_inv_with_volumes(volumes, include_phi2_dt, x)?;
            for (yi, &vi) in y.iter_mut().zip(vx.iter()) {
                *yi += gamma_t * vi;
            }
        }
        Ok(y)
    }

    /// Builds a group-wise preconditioner for `(gamma_t V_ref^{-1} + M)` where `gamma_t = alpha_0 / dt`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `gamma_t < 0`, `volumes` mismatches `n_cells`, or diagonal blocks fail SPD checks.
    pub fn build_time_shifted_precond(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
    ) -> Result<TimeShiftedMPrecond, NeutronicsError> {
        self.build_time_shifted_precond_with_kind(
            gamma_t,
            volumes,
            include_phi2_dt,
            self.precond_kind,
        )
    }

    /// Builds per-group time-shifted operators `(gamma_t V_ref^{-1} + M_{gg})` with an explicit
    /// preconditioner kind (allowing transient assembly to pass `PrecondKind::None` for the
    /// steady operator and factorize only the time-shifted blocks once).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `gamma_t < 0`, volume lengths mismatch, or preconditioner build fails.
    pub fn build_time_shifted_precond_with_kind(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        precond_kind: PrecondKind,
    ) -> Result<TimeShiftedMPrecond, NeutronicsError> {
        if !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != self.n_cells
            || volumes.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(NeutronicsError::InvalidInput(
                "invalid time-shifted preconditioner inputs".to_string(),
            ));
        }
        let wg_ops = self.within.full_ops("build_time_shifted_m_precond")?;
        let ng = self.n_groups;
        let nc = self.n_cells;
        if gamma_t > 0.0 && self.inv_vel.len() != nc * ng {
            return Err(NeutronicsError::InvalidInput(
                "build_time_shifted_m_precond requires expanded inv_vel (full operator)"
                    .to_string(),
            ));
        }
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let build_group = |g: usize| -> Result<
            (WithinGroupOperator, Option<CompactSp3>, WithinGroupPrecond),
            NeutronicsError,
        > {
            let mut op_g = wg_ops[g].clone();
            if gamma_t > 0.0 {
                match &mut op_g {
                    WithinGroupOperator::Sp3(bsr) => {
                        for (i, &vol) in volumes.iter().enumerate().take(nc) {
                            let w = gamma_t * vol * self.inv_vel[i * ng + g];
                            let col_u32 = usize_to_u32(i)?;
                            let k = find_bsr_entry(&bsr.indptr, &bsr.indices, i, col_u32)
                                .ok_or_else(|| {
                                    NeutronicsError::InvalidInput(format!(
                                        "missing BSR diagonal ({i},{i}) in time-shifted build"
                                    ))
                                })?;
                            bsr.blocks[k][0] += w;
                            bsr.blocks[k][1] += -2.0 * w;
                            bsr.blocks[k][2] += -2.0 * w;
                            bsr.blocks[k][3] += c22 * w;
                        }
                    }
                    WithinGroupOperator::P1(csr) => {
                        for (i, &vol) in volumes.iter().enumerate().take(nc) {
                            let w = gamma_t * vol * self.inv_vel[i * ng + g];
                            let col_u32 = usize_to_u32(i)?;
                            let k = find_bsr_entry(&csr.indptr, &csr.indices, i, col_u32)
                                .ok_or_else(|| {
                                    NeutronicsError::InvalidInput(format!(
                                        "missing CSR diagonal ({i},{i}) in time-shifted build"
                                    ))
                                })?;
                            csr.values[k] += w;
                        }
                    }
                }
            }
            let comp_g = compact_within(&op_g)?;
            let prec_g = WithinGroupPrecond::build(&op_g, precond_kind)?;
            Ok((op_g, comp_g, prec_g))
        };
        let parts: Vec<_> = if ng >= 4 && nc >= 256 {
            (0..ng)
                .into_par_iter()
                .map(build_group)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..ng).map(build_group).collect::<Result<Vec<_>, _>>()?
        };
        let mut within_group = Vec::with_capacity(ng);
        let mut compact = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        for (op_g, comp_g, prec_g) in parts {
            within_group.push(op_g);
            compact.push(comp_g);
            preconds.push(prec_g);
        }
        Ok(TimeShiftedMPrecond {
            within_group,
            compact,
            preconds,
        })
    }

    /// Builds an exact cell-wise 1-group Galerkin CMFD preconditioner for the space-time operator
    /// `A_st = gamma_t V_ref^{-1} + M - F_tr` using reference flux `phi_ref` (`toward-m10.md` §2.3).
    ///
    /// Returns `Ok(None)` when the mesh is too small (`< 4` cells), sparsity patterns differ across
    /// groups, or the coarse operator cannot be safely factored (caller falls back to fine `M^{-1}`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] only if `apply_time_shifted_m` or `apply_transient_fission` fails.
    /// Builds the exact Galerkin `1G` space-time `CMFD` coarse operator on the shared mesh CSR
    /// pattern and factors its full-matrix `ILU(0)` preconditioner.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "exact Galerkin 1G space-time CMFD assembly validates shared CSR pattern, collapses within-group coupling, and factors full-matrix ILU(0)"
    )]
    pub fn build_space_time_1g_cmfd(
        &self,
        gamma_t: f64,
        ref_volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        phi_ref: &[f64],
    ) -> Result<Option<SpaceTimeCmfd>, NeutronicsError> {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        if nc < 4 || ng == 0 || phi_ref.len() != self.total_dof() {
            return Ok(None);
        }
        let max_phi = phi_ref.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_phi.is_finite() || max_phi <= 0.0 {
            return Ok(None);
        }
        let Ok(wg_ops) = self.within.full_ops("build_space_time_1g_cmfd") else {
            return Ok(None);
        };
        let (indptr0, indices0): (&[u32], &[u32]) = match &wg_ops[0] {
            WithinGroupOperator::Sp3(b) => (&b.indptr, &b.indices),
            WithinGroupOperator::P1(c) => (&c.indptr, &c.indices),
        };
        for wg in &wg_ops[1..] {
            let (ip, idx): (&[u32], &[u32]) = match wg {
                WithinGroupOperator::Sp3(b) => (&b.indptr, &b.indices),
                WithinGroupOperator::P1(c) => (&c.indptr, &c.indices),
            };
            if ip != indptr0 || idx != indices0 {
                return Ok(None);
            }
        }
        let mut diag_slots = Vec::with_capacity(nc);
        for i in 0..nc {
            let (s, e) = csr_row_range(indptr0, i);
            let mut found = None;
            for k in s..e {
                let c = u32_to_usize(indices0[k]);
                if k > s && indices0[k] <= indices0[k - 1] {
                    return Ok(None);
                }
                if c == i {
                    found = Some(k);
                }
            }
            let Some(ds) = found else {
                return Ok(None);
            };
            diag_slots.push(ds);
        }

        let mut a_ref =
            self.apply_time_shifted_m(gamma_t, ref_volumes, include_phi2_dt, phi_ref)?;
        let f_ref = self.apply_transient_fission(inv_k0, w1, phi_ref)?;
        for (ai, &fi) in a_ref.iter_mut().zip(&f_ref) {
            *ai -= fi;
        }

        let nnz = indices0.len();
        let is_sp3 = matches!(self.mode, TransportMode::TransportSp3);
        let stride = if is_sp3 { 2 } else { 1 };
        let compute_row = |i: usize| -> Vec<f64> {
            let (s, e) = csr_row_range(indptr0, i);
            let mut row_vals = vec![0.0_f64; e - s];
            let mut row_sum = 0.0_f64;
            for g in 0..ng {
                row_sum += a_ref[g * dof_g + stride * i];
            }
            let mut off_sum = 0.0_f64;
            let mut diag_local = 0_usize;
            for (loc, k) in (s..e).enumerate() {
                let j = u32_to_usize(indices0[k]);
                if j == i {
                    diag_local = loc;
                    continue;
                }
                let mut v = 0.0_f64;
                if is_sp3 {
                    for (g, wg) in wg_ops.iter().enumerate() {
                        if let WithinGroupOperator::Sp3(bsr) = wg {
                            let blk = bsr.blocks[k];
                            let p0h = phi_ref[g * dof_g + 2 * j];
                            let p2 = phi_ref[g * dof_g + 2 * j + 1];
                            v += blk[0] * p0h + blk[1] * p2;
                        }
                    }
                } else {
                    for (g, wg) in wg_ops.iter().enumerate() {
                        if let WithinGroupOperator::P1(csr) = wg {
                            v += csr.values[k] * phi_ref[g * dof_g + j];
                        }
                    }
                }
                row_vals[loc] = v;
                off_sum += v;
            }
            row_vals[diag_local] = row_sum - off_sum;
            row_vals
        };

        let mut values = Vec::with_capacity(nnz);
        if nc >= 512 {
            let rows: Vec<Vec<f64>> = (0..nc).into_par_iter().map(compute_row).collect();
            for r in rows {
                values.extend_from_slice(&r);
            }
        } else {
            for i in 0..nc {
                values.extend_from_slice(&compute_row(i));
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }

        let mean_diag =
            diag_slots.iter().map(|&ds| values[ds].abs()).sum::<f64>() / usize_to_f64(nc);
        if !mean_diag.is_finite() || mean_diag <= 0.0 {
            return Ok(None);
        }
        // Full-matrix serial ILU(0) over all `nc` coarse cells: preserves every axial and lateral
        // edge (no slab-boundary coupling loss on near-critical cores) and runs completely inside
        // L2 cache without Rayon thread-pool barriers. Regularizes any near-zero pivot locally
        // instead of aborting the whole factorization to Jacobi.
        let mut lu = values.clone();
        let mut inv_diag = vec![0.0_f64; nc];
        let pivot_floor = (1.0e-8 * mean_diag).max(1.0e-30);
        let mut is_ilu = true;
        for i in 0..nc {
            let (s_i, e_i) = csr_row_range(indptr0, i);
            let d_i = diag_slots[i];
            for k in s_i..d_i {
                let col = u32_to_usize(indices0[k]);
                let mult = lu[k] * inv_diag[col];
                if !mult.is_finite() {
                    is_ilu = false;
                    break;
                }
                lu[k] = mult;
                let (_, e_c) = csr_row_range(indptr0, col);
                let mut p_c = diag_slots[col] + 1;
                let mut p_i = k + 1;
                while p_c < e_c && p_i < e_i {
                    let jc = indices0[p_c];
                    let ji = indices0[p_i];
                    match jc.cmp(&ji) {
                        std::cmp::Ordering::Equal => {
                            lu[p_i] -= mult * lu[p_c];
                            p_c += 1;
                            p_i += 1;
                        }
                        std::cmp::Ordering::Less => p_c += 1,
                        std::cmp::Ordering::Greater => p_i += 1,
                    }
                }
            }
            if !is_ilu {
                break;
            }
            let raw_piv = lu[d_i];
            if !raw_piv.is_finite() {
                is_ilu = false;
                break;
            }
            let piv = if raw_piv.abs() < pivot_floor {
                let sign = if raw_piv < 0.0 { -1.0 } else { 1.0 };
                let reg = sign * pivot_floor;
                lu[d_i] = reg;
                reg
            } else {
                raw_piv
            };
            inv_diag[i] = 1.0 / piv;
        }
        if !is_ilu {
            for (i, &ds) in diag_slots.iter().enumerate() {
                let d = values[ds];
                if !d.is_finite() || d.abs() <= 1.0e-30 {
                    return Ok(None);
                }
                inv_diag[i] = 1.0 / d;
            }
        }
        Ok(Some(SpaceTimeCmfd {
            nc,
            ng,
            dof_g,
            is_sp3,
            indptr: indptr0.to_vec(),
            indices: indices0.to_vec(),
            diag_slots,
            values,
            lu,
            inv_diag,
            is_ilu,
            phi_ref: phi_ref.to_vec(),
        }))
    }

    /// Applies `(gamma_t V_ref^{-1} + M)^{-1} rhs` via forward Gauss-Seidel group sweep using a
    /// prebuilt [`TimeShiftedMPrecond`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on dimension mismatch, disallowed upscatter, or inner PCG failure.
    /// Strictly linear block-downscatter preconditioner for `(gamma_t V_ref^{-1} + M)^{-1} rhs`
    /// using `n_sweeps` fixed Richardson-preconditioned `IC(0)` sweeps per group (no nested PCG).
    ///
    /// Being a fixed linear operator, it preserves exact right-preconditioned GMRES orthogonality
    /// and converges to full `linear_tol` (including `1e-13` verification tolerances) while
    /// avoiding serial per-group inner PCG solves.
    ///
    /// In-place variant of [`Self::apply_time_shifted_m_precond`] writing into `x_out`.
    pub(crate) fn apply_time_shifted_m_precond_into(
        &self,
        precond: &TimeShiftedMPrecond,
        rhs: &[f64],
        n_sweeps: usize,
        x_out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if precond.within_group.len() != ng
            || rhs.len() != total
            || x_out.len() != total
            || n_sweeps == 0
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond dimension mismatch".to_string(),
            ));
        }
        if self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond requires downscatter-only operator"
                    .to_string(),
            ));
        }
        x_out.fill(0.0);
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut phi0_cell = vec![0.0_f64; self.n_cells * ng];
        let mut tmp = if n_sweeps > 1 {
            vec![0.0_f64; dof_g]
        } else {
            Vec::new()
        };
        let mut corr = if n_sweeps > 1 {
            vec![0.0_f64; dof_g]
        } else {
            Vec::new()
        };
        for g in 0..ng {
            let g_off = g * dof_g;
            group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
            self.accumulate_in_scatter_rhs_cell_cache(
                &self.scat_flat,
                g,
                &phi0_cell,
                &mut group_rhs,
            );
            let x_g = &mut x_out[g_off..g_off + dof_g];
            precond.preconds[g].apply(&group_rhs, x_g);
            for _ in 1..n_sweeps {
                matvec_within(
                    &precond.within_group[g],
                    precond.compact[g].as_ref(),
                    x_g,
                    &mut tmp,
                );
                for (ti, &bi) in tmp.iter_mut().zip(group_rhs.iter()) {
                    *ti = bi - *ti;
                }
                precond.preconds[g].apply(&tmp, &mut corr);
                for (xi, &ci) in x_g.iter_mut().zip(corr.iter()) {
                    *xi += ci;
                }
            }
            if g + 1 < ng {
                self.update_phi0_cell_group(x_g, g, &mut phi0_cell);
            }
        }
        Ok(())
    }

    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or if upscatter is present.
    pub fn apply_time_shifted_m_precond(
        &self,
        precond: &TimeShiftedMPrecond,
        rhs: &[f64],
        n_sweeps: usize,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let mut x = vec![0.0_f64; self.total_dof()];
        self.apply_time_shifted_m_precond_into(precond, rhs, n_sweeps, &mut x)?;
        Ok(x)
    }

    /// Solves `(gamma_t V_ref^{-1} + M) x = rhs` via per-group preconditioned PCG sweeps
    /// (supporting thermal upscatter Gauss-Seidel when `allow_upscatter` is `true`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch, invalid upscatter setting, or non-convergence.
    pub fn solve_time_shifted_m_inv(
        &self,
        precond: &TimeShiftedMPrecond,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if precond.within_group.len() != ng || rhs.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "time-shifted M^{-1} length mismatch".to_string(),
            ));
        }
        if !allow_upscatter && self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let b_norm = dot(rhs, rhs).sqrt();
        if !b_norm.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "time-shifted rhs contains non-finite value".to_string(),
            ));
        }
        if b_norm == 0.0 {
            return Ok(vec![0.0_f64; total]);
        }
        let mut x = match x_init {
            Some(init) if init.len() == total => init.to_vec(),
            _ => vec![0.0_f64; total],
        };
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut phi0_cell = vec![0.0_f64; self.n_cells * ng];
        if x_init.is_some() && allow_upscatter {
            self.init_phi0_cell_all(&x, &mut phi0_cell);
        }
        let mut pcg_ws = PcgWorkspace::default();
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };
        let mut prev_g = vec![0.0_f64; if allow_upscatter { dof_g } else { 0 }];
        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            for g in 0..ng {
                let g_off = g * dof_g;
                group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                self.accumulate_in_scatter_rhs_cell_cache(
                    &self.scat_flat,
                    g,
                    &phi0_cell,
                    &mut group_rhs,
                );
                if allow_upscatter {
                    prev_g.copy_from_slice(&x[g_off..g_off + dof_g]);
                }
                solve_within_with_precond_into_slice(
                    &precond.within_group[g],
                    precond.compact[g].as_ref(),
                    &precond.preconds[g],
                    &group_rhs,
                    &mut x[g_off..g_off + dof_g],
                    allow_upscatter && sweep > 0,
                    within_tol,
                    max_inner,
                    &mut pcg_ws,
                    None,
                )?;
                let x_g = &x[g_off..g_off + dof_g];
                if allow_upscatter {
                    for (&sk, &xk) in x_g.iter().zip(prev_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                }
                if g + 1 < ng || allow_upscatter {
                    self.update_phi0_cell_group(x_g, g, &mut phi0_cell);
                }
            }
            if !allow_upscatter || max_delta <= upscat_tol * max_norm.max(1.0) {
                return Ok(x);
            }
        }
        Err(NeutronicsError::NonConverged(
            "time-shifted upscatter sweep did not converge".to_string(),
        ))
    }
}

// - structures section                                                               - //

/// Prebuilt `(gamma_t V_ref^{-1} + M)` within-group operators and preconditioners for transient
/// linear solves (`ATOME-SPEC-02` Eqs. 3.8 & 3.12).
#[derive(Clone, Debug)]
pub struct TimeShiftedMPrecond {
    within_group: Vec<WithinGroupOperator>,
    compact: Vec<Option<CompactSp3>>,
    preconds: Vec<WithinGroupPrecond>,
}

/// Exact 1-group cell-wise Galerkin CMFD coarse preconditioner for the space-time linear system
/// `(gamma_t V^{-1} + M - F_tr) x = b` (`toward-m10.md` §2.3 & Finding #11).
pub struct SpaceTimeCmfd {
    nc: usize,
    ng: usize,
    dof_g: usize,
    is_sp3: bool,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    values: Vec<f64>,
    lu: Vec<f64>,
    inv_diag: Vec<f64>,
    is_ilu: bool,
    phi_ref: Vec<f64>,
}

impl SpaceTimeCmfd {
    // functions
    pub(crate) fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.nc;
        for (i, yi) in y[..nc].iter_mut().enumerate() {
            let (s, e) = csr_row_range(&self.indptr, i);
            let mut acc = 0.0_f64;
            for (&col, &val) in self.indices[s..e].iter().zip(&self.values[s..e]) {
                acc += val * x[u32_to_usize(col)];
            }
            *yi = acc;
        }
    }

    pub(super) fn apply_precond(&self, rhs: &[f64], out: &mut [f64]) {
        let nc = self.nc;
        if !self.is_ilu {
            for ((dst, &r), &id) in
                out[..nc].iter_mut().zip(&rhs[..nc]).zip(&self.inv_diag)
            {
                *dst = r * id;
            }
            return;
        }
        for i in 0..nc {
            let s = u32_to_usize(self.indptr[i]);
            let d = self.diag_slots[i];
            let mut sum = rhs[i];
            for k in s..d {
                sum -= self.lu[k] * out[u32_to_usize(self.indices[k])];
            }
            out[i] = sum;
        }
        for i in (0..nc).rev() {
            let d = self.diag_slots[i];
            let e = u32_to_usize(self.indptr[i + 1]);
            let mut sum = out[i];
            for k in (d + 1)..e {
                sum -= self.lu[k] * out[u32_to_usize(self.indices[k])];
            }
            out[i] = sum * self.inv_diag[i];
        }
    }

    /// Restricts a fine residual vector onto cell-wise 1-group balance by summing row-0 entries
    /// across all energy groups `g = 0..ng`.
    pub(crate) fn restrict_row0(&self, fine: &[f64]) -> Vec<f64> {
        let (nc, ng, dof_g) = (self.nc, self.ng, self.dof_g);
        let stride = if self.is_sp3 { 2 } else { 1 };
        let mut r_c = vec![0.0_f64; nc];
        if nc >= 4096 {
            r_c.par_iter_mut().enumerate().for_each(|(i, ri)| {
                let mut sum = 0.0_f64;
                for g in 0..ng {
                    sum += fine[g * dof_g + stride * i];
                }
                *ri = sum;
            });
        } else {
            for (i, ri) in r_c.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for g in 0..ng {
                    sum += fine[g * dof_g + stride * i];
                }
                *ri = sum;
            }
        }
        r_c
    }

    /// Prolongs coarse cell multipliers `e_c` using `phi_ref` and accumulates into `fine` in place.
    pub fn prolong_add(&self, e_c: &[f64], fine: &mut [f64]) {
        let (nc, dof_g) = (self.nc, self.dof_g);
        let is_sp3 = self.is_sp3;
        let update_group = |g: usize, f_g: &mut [f64]| {
            let p_g = &self.phi_ref[g * dof_g..(g + 1) * dof_g];
            if is_sp3 {
                for (i, &ec) in e_c.iter().enumerate().take(nc) {
                    f_g[2 * i] += ec * p_g[2 * i];
                    f_g[2 * i + 1] += ec * p_g[2 * i + 1];
                }
            } else {
                for (i, &ec) in e_c.iter().enumerate().take(nc) {
                    f_g[i] += ec * p_g[i];
                }
            }
        };
        if self.ng >= 4 && nc >= 256 {
            fine.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, f_g)| update_group(g, f_g));
        } else {
            for (g, f_g) in fine.chunks_mut(dof_g).enumerate() {
                update_group(g, f_g);
            }
        }
    }

    /// Solves the 1-group Galerkin coarse system `A_c e_c = R(r_fine)` via L2-cache serial
    /// full-matrix `ILU(0)` `BiCGSTAB` to relative tolerance `rel_tol`.
    pub(crate) fn solve_correction(
        &self,
        r_fine: &[f64],
        rel_tol: f64,
    ) -> Option<Vec<f64>> {
        let b = self.restrict_row0(r_fine);
        self.solve_coarse_rhs(b, rel_tol, 80)
    }

    /// Solves `A_c e_c = b` for a pre-restricted coarse RHS `b` (`len == nc`) with capped iterations.
    #[must_use]
    pub fn solve_coarse_rhs(
        &self,
        b: Vec<f64>,
        rel_tol: f64,
        max_iters: usize,
    ) -> Option<Vec<f64>> {
        let n = self.nc;
        if b.len() != n {
            return None;
        }
        let b_norm = dot(&b, &b).sqrt();
        if !b_norm.is_finite() {
            return None;
        }
        if b_norm == 0.0 {
            return Some(vec![0.0_f64; n]);
        }
        let tol = rel_tol.clamp(1.0e-12, 1.0e-2) * b_norm;
        let mut x = vec![0.0_f64; n];
        let mut r = b.clone();
        let r_hat = b;
        let mut p = r.clone();
        let mut v = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        let mut s = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        let mut t = vec![0.0_f64; n];

        let mut rho_prev = dot(&r_hat, &r);
        if !rho_prev.is_finite() || rho_prev.abs() <= 1.0e-300 {
            return None;
        }

        for _iter in 0..max_iters.max(1) {
            self.apply_precond(&p, &mut y);
            self.matvec(&y, &mut v);
            let denom = dot(&r_hat, &v);
            if !denom.is_finite() || denom.abs() <= 1.0e-300 {
                return None;
            }
            let alpha = rho_prev / denom;
            let mut s_norm_sq = 0.0_f64;
            for ((sk, &rk), &vk) in s.iter_mut().zip(&r).zip(&v) {
                let sv = rk - alpha * vk;
                *sk = sv;
                s_norm_sq += sv * sv;
            }
            if !s_norm_sq.is_finite() {
                return None;
            }
            if s_norm_sq.sqrt() <= tol {
                for (xk, &yk) in x.iter_mut().zip(&y) {
                    *xk += alpha * yk;
                }
                return x.iter().all(|val| val.is_finite()).then_some(x);
            }

            self.apply_precond(&s, &mut z);
            self.matvec(&z, &mut t);
            let mut tt = 0.0_f64;
            let mut ts = 0.0_f64;
            for (&tk, &sk) in t.iter().zip(&s) {
                tt += tk * tk;
                ts += tk * sk;
            }
            if !tt.is_finite() || tt <= 1.0e-300 || !ts.is_finite() {
                return None;
            }
            let omega = ts / tt;
            if !omega.is_finite() || omega == 0.0 {
                return None;
            }
            let mut r_norm_sq = 0.0_f64;
            for i in 0..n {
                x[i] += alpha * y[i] + omega * z[i];
                let ri = s[i] - omega * t[i];
                r[i] = ri;
                r_norm_sq += ri * ri;
            }
            if !r_norm_sq.is_finite() {
                return None;
            }
            if r_norm_sq.sqrt() <= tol {
                return x.iter().all(|val| val.is_finite()).then_some(x);
            }
            let rho_new = dot(&r_hat, &r);
            if !rho_new.is_finite() || rho_new.abs() <= 1.0e-300 {
                return None;
            }
            let beta = (rho_new / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                return None;
            }
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            rho_prev = rho_new;
        }
        x.iter().all(|val| val.is_finite()).then_some(x)
    }
}
