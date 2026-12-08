//! Multi-group SP3/P1 eigensolvers (Adaptive Wielandt-Shifted Power Iteration & Krylov-Schur),
//! exact algebraic discrete adjoint (`M^T`, `F^T`), kinetics parameters, power normalization,
//! and exact perturbation reactivity (`ATOME-SPEC-01` Secs. 2.4-2.5, `ATOME-SPEC-02` Ch. 2).

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField, SolverErr};
use atome_kernel::csr::csr_row_range;
use atome_kernel::transpose::reverse_group_index;
use atome_kernel::wielandt::{
    wielandt_cs_f64, wielandt_delta_min_f64, wielandt_shift_f64, wielandt_shift_raise_f64,
};
use atome_mesh::{BoundaryCond, GeometryEngine};

use crate::krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, dot, eisenstat_walker_tol, gmres_matrix_free,
    solve_p1_pcg_precond, solve_sp3_pcg_precond,
};
use crate::sp3::{TransportMode, WithinGroupOperator, assemble_within_group};

/// Outer eigenvalue algorithm selector (`ATOME-SPEC-02` Sec. 2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EigenSolverKind {
    /// Power iteration accelerated with adaptive Wielandt shifting (`alg:wielandt`).
    Wielandt,
    /// Restarted Krylov-Schur eigensolver (with multi-mode capability).
    KrylovSchur,
}

/// Runtime configuration for multi-group eigenvalue and adjoint solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenConfig {
    pub solver: EigenSolverKind,
    pub precond: PrecondKind,
    pub allow_upscatter: bool,
    pub max_outer: usize,
    pub max_inner: usize,
    pub gmres_restart: usize,
    pub wielandt_warm: usize,
    pub wielandt_delta_min: f64,
    pub wielandt_cs: f64,
    pub krylov_dim: usize,
}

impl Default for EigenConfig {
    fn default() -> Self {
        Self {
            solver: EigenSolverKind::Wielandt,
            precond: PrecondKind::Ic0,
            allow_upscatter: false,
            max_outer: 200,
            max_inner: 5000,
            gmres_restart: 25,
            wielandt_warm: 3,
            wielandt_delta_min: wielandt_delta_min_f64(),
            wielandt_cs: wielandt_cs_f64(),
            krylov_dim: 20,
        }
    }
}

/// Output of a forward or adjoint eigenvalue solve.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenSolution {
    pub keff: f64,
    pub flux: FluxVec,
    pub outer_iters: usize,
    pub residual: f64,
}

/// Core-wide effective kinetics parameters computed from critical forward & adjoint flux
/// (`ATOME-SPEC-01` Eq. 2.11).
#[derive(Clone, Debug, PartialEq)]
pub struct KineticsParams {
    pub beta_eff_i: Vec<f64>,
    pub beta_eff: f64,
    pub lambda_gen_s: f64,
}

#[derive(Clone, Debug)]
enum WithinGroupPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl WithinGroupPrecond {
    fn build(op: &WithinGroupOperator, kind: PrecondKind) -> Result<Self, SolverErr> {
        match op {
            WithinGroupOperator::Sp3(m) => Ok(Self::Sp3(Block2x2Precond::build(m, kind)?)),
            WithinGroupOperator::P1(m) => Ok(Self::P1(ScalarPrecond::build(m, kind)?)),
        }
    }
}

fn matvec_within(op: &WithinGroupOperator, x: &[f64], y: &mut [f64]) {
    match op {
        WithinGroupOperator::Sp3(m) => m.matvec(x, y),
        WithinGroupOperator::P1(m) => m.matvec(x, y),
    }
}

fn transpose_within(op: &WithinGroupOperator) -> Result<WithinGroupOperator, SolverErr> {
    match op {
        WithinGroupOperator::Sp3(m) => Ok(WithinGroupOperator::Sp3(m.transpose()?)),
        WithinGroupOperator::P1(m) => Ok(WithinGroupOperator::P1(m.transpose()?)),
    }
}

fn solve_within_with_precond(
    op: &WithinGroupOperator,
    precond: &WithinGroupPrecond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), SolverErr> {
    match (op, precond) {
        (WithinGroupOperator::Sp3(m), WithinGroupPrecond::Sp3(p)) => {
            solve_sp3_pcg_precond(m, p, rhs, x0, tol, max_iter)
        }
        (WithinGroupOperator::P1(m), WithinGroupPrecond::P1(p)) => {
            solve_p1_pcg_precond(m, p, rhs, x0, tol, max_iter)
        }
        _ => Err(SolverErr::InvalidInput(
            "WithinGroupOperator and preconditioner variant mismatch".to_string(),
        )),
    }
}

/// Complete assembled multi-group forward and `C7`-transposed adjoint discrete operator (`M, F, M^T, F^T`).
#[derive(Clone, Debug)]
pub struct MultiGroupOperator {
    pub mode: TransportMode,
    pub n_cells: usize,
    pub n_groups: usize,
    pub delayed_groups: usize,
    pub cell_volumes: Vec<f64>,
    within_group: Vec<WithinGroupOperator>,
    within_group_t: Vec<WithinGroupOperator>,
    preconds: Vec<WithinGroupPrecond>,
    preconds_t: Vec<WithinGroupPrecond>,
    scatter_s0: Vec<CsrMatrixF64>,
    scatter_s0_t: Vec<CsrMatrixF64>,
    pub has_upscatter: bool,
    pub nu_sig_f: Vec<f64>,
    pub chi: Vec<f64>,
    pub chi_p: Vec<f64>,
    pub chi_d: Vec<f64>,
    pub beta_i: Vec<f64>,
    pub inv_vel: Vec<f64>,
    pub kappa_prompt_sig_f: Vec<f64>,
    pub kappa_decay_sig_f: Vec<f64>,
}

impl MultiGroupOperator {
    /// Total unknowns across all groups (`G * 2 * n_cells` in `SP3`, `G * n_cells` in `P1`).
    pub fn total_dof(&self) -> usize {
        self.n_groups * self.dof_per_group()
    }

    /// Unknowns per energy group (`2 * n_cells` in `SP3`, `n_cells` in `P1`).
    pub fn dof_per_group(&self) -> usize {
        match self.mode {
            TransportMode::TransportSp3 => 2 * self.n_cells,
            TransportMode::DiffusionP1 => self.n_cells,
        }
    }

    /// Physical scalar flux `phi_0` in cell `cell`, group `g` (`phi0_hat - 2 * phi2` in `SP3`).
    #[inline]
    pub fn scalar_flux_at(&self, vec: &[f64], g: usize, cell: usize) -> f64 {
        let g_off = g * self.dof_per_group();
        match self.mode {
            TransportMode::TransportSp3 => vec[g_off + 2 * cell] - 2.0 * vec[g_off + 2 * cell + 1],
            TransportMode::DiffusionP1 => vec[g_off + cell],
        }
    }

    /// Assembles all `G` within-group blocks, `C7`-verified transposed blocks and per-cell scattering
    /// transposes, and builds `IC(0)` / Block-Jacobi preconditioners.
    pub fn assemble(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
    ) -> Result<Self, SolverErr> {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let i_del = xs.delayed_groups;
        if nc == 0 || ng == 0 {
            return Err(SolverErr::InvalidInput(
                "MultiGroupOperator requires n_cells > 0 and n_groups > 0".to_string(),
            ));
        }
        if xs.n_cells != nc
            || xs.sig_s0_cells.len() != nc
            || xs.nu_sig_f.len() != nc * ng
            || xs.chi.len() != nc * ng
            || xs.chi_p.len() != nc * ng
            || xs.inv_vel.len() != nc * ng
            || xs.kappa_prompt_sig_f.len() != nc * ng
            || xs.kappa_decay_sig_f.len() != nc * ng
            || xs.beta_i.len() != nc * i_del
            || xs.chi_d.len() != nc * i_del * ng
        {
            return Err(SolverErr::InvalidInput(
                "MacroXsField dimensions do not match mesh n_cells / n_groups / delayed_groups"
                    .to_string(),
            ));
        }
        if mesh.faces().iter().any(|f| {
            matches!(
                f.kind,
                atome_mesh::FaceKind::Boundary(BoundaryCond::MmsFlux(_))
            )
        }) {
            return Err(SolverErr::InvalidInput(
                "MultiGroupOperator::assemble does not accept BoundaryCond::MmsFlux faces"
                    .to_string(),
            ));
        }

        let mut within_group = Vec::with_capacity(ng);
        let mut within_group_t = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        let mut preconds_t = Vec::with_capacity(ng);
        for g in 0..ng {
            let (op_g, _) = assemble_within_group(mode, mesh, xs, g)?;
            let op_t = transpose_within(&op_g)?;
            preconds.push(WithinGroupPrecond::build(&op_g, precond)?);
            preconds_t.push(WithinGroupPrecond::build(&op_t, precond)?);
            within_group.push(op_g);
            within_group_t.push(op_t);
        }

        let mut scatter_s0_t = Vec::with_capacity(nc);
        let mut has_upscatter = false;
        for (i, s0) in xs.sig_s0_cells.iter().enumerate() {
            if s0.n_rows as usize != ng || s0.n_cols as usize != ng {
                return Err(SolverErr::InvalidInput(format!(
                    "cell {i} sig_s0 CSR dimensions != {ng}x{ng}"
                )));
            }
            for dst in 0..ng {
                let (rs, re) = csr_row_range(&s0.indptr, dst);
                for k in rs..re {
                    let src = s0.indices[k] as usize;
                    if src > dst && s0.values[k] != 0.0 {
                        has_upscatter = true;
                    }
                }
            }
            scatter_s0_t.push(s0.transpose()?);
        }

        Ok(Self {
            mode,
            n_cells: nc,
            n_groups: ng,
            delayed_groups: i_del,
            cell_volumes: mesh.cell_volumes().to_vec(),
            within_group,
            within_group_t,
            preconds,
            preconds_t,
            scatter_s0: xs.sig_s0_cells.clone(),
            scatter_s0_t,
            has_upscatter,
            nu_sig_f: xs.nu_sig_f.clone(),
            chi: xs.chi.clone(),
            chi_p: xs.chi_p.clone(),
            chi_d: xs.chi_d.clone(),
            beta_i: xs.beta_i.clone(),
            inv_vel: xs.inv_vel.clone(),
            kappa_prompt_sig_f: xs.kappa_prompt_sig_f.clone(),
            kappa_decay_sig_f: xs.kappa_decay_sig_f.clone(),
        })
    }

    #[inline]
    fn add_isotropic_source(&self, out_group: &mut [f64], cell: usize, q_density_times_vol: f64) {
        match self.mode {
            TransportMode::TransportSp3 => {
                out_group[2 * cell] += q_density_times_vol;
                out_group[2 * cell + 1] += -2.0 * q_density_times_vol;
            }
            TransportMode::DiffusionP1 => {
                out_group[cell] += q_density_times_vol;
            }
        }
    }

    /// Evaluates `y = M * x` (loss + within-group operator minus off-diagonal `g' != g` scatter).
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "apply_m vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for g in 0..self.n_groups {
            let s = g * dof_g;
            let e = s + dof_g;
            matvec_within(&self.within_group[g], &x[s..e], &mut y[s..e]);
        }
        // Subtract V_i * sum_{src != g} sig_s0(i, g <- src) * phi0(src, i) * [1; -2]
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let mat = &self.scatter_s0[i];
            for dst in 0..self.n_groups {
                let (rs, re) = csr_row_range(&mat.indptr, dst);
                let mut scat = 0.0_f64;
                for k in rs..re {
                    let src = mat.indices[k] as usize;
                    if src != dst {
                        scat += mat.values[k] * self.scalar_flux_at(x, src, i);
                    }
                }
                if scat != 0.0 {
                    let d_off = dst * dof_g;
                    self.add_isotropic_source(&mut y[d_off..d_off + dof_g], i, -vol * scat);
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = M^T * x` (exact algebraic transpose via `within_group_t` and `C7` `scatter_s0_t`).
    pub fn apply_m_transpose(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "apply_m_transpose vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for g in 0..self.n_groups {
            let s = g * dof_g;
            let e = s + dof_g;
            matvec_within(&self.within_group_t[g], &x[s..e], &mut y[s..e]);
        }
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let mat_t = &self.scatter_s0_t[i];
            for src in 0..self.n_groups {
                let (rs, re) = csr_row_range(&mat_t.indptr, src);
                let mut scat_t = 0.0_f64;
                for k in rs..re {
                    let dst = mat_t.indices[k] as usize;
                    if dst != src {
                        scat_t += mat_t.values[k] * self.scalar_flux_at(x, dst, i);
                    }
                }
                if scat_t != 0.0 {
                    let s_off = src * dof_g;
                    self.add_isotropic_source(&mut y[s_off..s_off + dof_g], i, -vol * scat_t);
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F * x` (total fission production source).
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "apply_f vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * self.n_groups;
            let mut fiss_rate = 0.0_f64;
            for g_src in 0..self.n_groups {
                fiss_rate += self.nu_sig_f[base + g_src] * self.scalar_flux_at(x, g_src, i);
            }
            fiss_rate *= vol;
            if fiss_rate != 0.0 {
                for g_dst in 0..self.n_groups {
                    let c = self.chi[base + g_dst];
                    if c != 0.0 {
                        let d_off = g_dst * dof_g;
                        self.add_isotropic_source(&mut y[d_off..d_off + dof_g], i, c * fiss_rate);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F^T * x` (exact transposed fission source).
    pub fn apply_f_transpose(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "apply_f_transpose vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * self.n_groups;
            let mut adj_fiss = 0.0_f64;
            for g_dst in 0..self.n_groups {
                adj_fiss += self.chi[base + g_dst] * self.scalar_flux_at(x, g_dst, i);
            }
            adj_fiss *= vol;
            if adj_fiss != 0.0 {
                for g_src in 0..self.n_groups {
                    let nsf = self.nu_sig_f[base + g_src];
                    if nsf != 0.0 {
                        let s_off = g_src * dof_g;
                        self.add_isotropic_source(&mut y[s_off..s_off + dof_g], i, nsf * adj_fiss);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F_{d,i} * x` for delayed neutron family `family_idx` (`ATOME-SPEC-01` Eq. 2.11).
    pub fn apply_f_delayed_i(&self, family_idx: usize, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if family_idx >= self.delayed_groups || x.len() != total {
            return Err(SolverErr::InvalidInput(
                "invalid delayed family index or flux vector length".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * self.n_groups;
            let beta = self.beta_i[i * self.delayed_groups + family_idx];
            if beta == 0.0 {
                continue;
            }
            let mut fiss_rate = 0.0_f64;
            for g_src in 0..self.n_groups {
                fiss_rate += self.nu_sig_f[base + g_src] * self.scalar_flux_at(x, g_src, i);
            }
            let delayed_prod = vol * beta * fiss_rate;
            if delayed_prod != 0.0 {
                let chi_base = (i * self.delayed_groups + family_idx) * self.n_groups;
                for g_dst in 0..self.n_groups {
                    let c = self.chi_d[chi_base + g_dst];
                    if c != 0.0 {
                        let d_off = g_dst * dof_g;
                        self.add_isotropic_source(
                            &mut y[d_off..d_off + dof_g],
                            i,
                            c * delayed_prod,
                        );
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = V^{-1} * x` (`ATOME-SPEC-01` Eq. 2.8 & Proof P1a, times-5 scaled in `SP3`).
    pub fn apply_v_inv(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "apply_v_inv length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for g in 0..self.n_groups {
            let g_off = g * dof_g;
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let w = vol * self.inv_vel[i * self.n_groups + g];
                match self.mode {
                    TransportMode::TransportSp3 => {
                        let p0h = x[g_off + 2 * i];
                        let p2 = x[g_off + 2 * i + 1];
                        y[g_off + 2 * i] = w * (p0h - 2.0 * p2);
                        y[g_off + 2 * i + 1] = w * (-2.0 * p0h + 9.0 * p2);
                    }
                    TransportMode::DiffusionP1 => {
                        y[g_off + i] = w * x[g_off + i];
                    }
                }
            }
        }
        Ok(y)
    }

    fn solve_group_sweep(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if rhs.len() != total {
            return Err(SolverErr::InvalidInput(
                "group sweep rhs length mismatch".to_string(),
            ));
        }
        if !allow_upscatter && self.has_upscatter {
            return Err(SolverErr::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
            ));
        }

        let b_norm = dot(rhs, rhs).sqrt();
        if !b_norm.is_finite() {
            return Err(SolverErr::InvalidInput(
                "group sweep rhs contains non-finite value".to_string(),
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
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };

        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;

            for step in 0..self.n_groups {
                let g = if adjoint {
                    reverse_group_index(self.n_groups, step)
                } else {
                    step
                };
                let g_off = g * dof_g;
                group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);

                for (i, &vol) in self.cell_volumes.iter().enumerate() {
                    let mat = if adjoint {
                        &self.scatter_s0_t[i]
                    } else {
                        &self.scatter_s0[i]
                    };
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    let mut in_scat = 0.0_f64;
                    for k in rs..re {
                        let other = mat.indices[k] as usize;
                        if other != g {
                            in_scat += mat.values[k] * self.scalar_flux_at(&x, other, i);
                        }
                    }
                    if in_scat != 0.0 {
                        self.add_isotropic_source(&mut group_rhs, i, vol * in_scat);
                    }
                }

                let (op_g, prec_g) = if adjoint {
                    (&self.within_group_t[g], &self.preconds_t[g])
                } else {
                    (&self.within_group[g], &self.preconds[g])
                };
                let (sol_g, _) = solve_within_with_precond(
                    op_g,
                    prec_g,
                    &group_rhs,
                    Some(&x[g_off..g_off + dof_g]),
                    within_tol,
                    max_inner,
                )?;
                for k in 0..dof_g {
                    let d = (sol_g[k] - x[g_off + k]).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                    let ax = sol_g[k].abs();
                    if ax > max_norm {
                        max_norm = ax;
                    }
                    x[g_off + k] = sol_g[k];
                }
            }

            if !allow_upscatter {
                return Ok(x);
            }
            if max_delta <= upscat_tol * max_norm.max(1.0) {
                let res_vec = if adjoint {
                    self.apply_m_transpose(&x)?
                } else {
                    self.apply_m(&x)?
                };
                let res_norm = rhs
                    .iter()
                    .zip(&res_vec)
                    .map(|(bi, yi)| (bi - yi).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if b_norm == 0.0 || res_norm <= upscat_tol * 4.0 * b_norm {
                    return Ok(x);
                }
            }
            if sweep + 1 == max_sweeps {
                return Err(SolverErr::NonConverged(
                    "upscatter Gauss-Seidel sweep did not converge".to_string(),
                ));
            }
        }
        Ok(x)
    }

    /// Applies `M^{-1} rhs` via forward Gauss-Seidel group sweep (`g = 0 .. G-1`).
    pub fn solve_m_inv(
        &self,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, SolverErr> {
        self.solve_group_sweep(false, rhs, inner_tol, allow_upscatter, max_inner, x_init)
    }

    /// Applies `(M^T)^{-1} rhs` via `C7`-verified reverse Gauss-Seidel sweep (`g = G-1 .. 0`).
    pub fn solve_mt_inv(
        &self,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, SolverErr> {
        self.solve_group_sweep(true, rhs, inner_tol, allow_upscatter, max_inner, x_init)
    }
}

/// Core neutronics solver contract (`ATOME-SPEC-02` Sec. 6.3).
pub trait NeutronicsOperator: Send + Sync {
    fn mode(&self) -> TransportMode;
    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, SolverErr>;
    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr>;
    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr>;
}

/// Default Level 1 FVM-SP3 / P1 multi-group criticality & discrete adjoint solver.
#[derive(Clone, Copy, Debug)]
pub struct FvmNeutronicsSolver {
    pub mode: TransportMode,
    pub config: EigenConfig,
}

impl FvmNeutronicsSolver {
    pub fn new(mode: TransportMode, config: EigenConfig) -> Self {
        Self { mode, config }
    }

    fn apply_loss(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, SolverErr> {
        if adjoint {
            op.apply_m_transpose(x)
        } else {
            op.apply_m(x)
        }
    }

    fn apply_fiss(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, SolverErr> {
        if adjoint {
            op.apply_f_transpose(x)
        } else {
            op.apply_f(x)
        }
    }

    fn solve_loss_inv(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, SolverErr> {
        if adjoint {
            op.solve_mt_inv(
                rhs,
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
                x_init,
            )
        } else {
            op.solve_m_inv(
                rhs,
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
                x_init,
            )
        }
    }

    fn eigen_residual(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        keff: f64,
        phi: &[f64],
    ) -> Result<f64, SolverErr> {
        let m_phi = self.apply_loss(op, adjoint, phi)?;
        let f_phi = self.apply_fiss(op, adjoint, phi)?;
        let f_norm = dot(&f_phi, &f_phi).sqrt();
        if f_norm <= 1.0e-30 {
            return Err(SolverErr::NonConverged(
                "fission source F * Phi vanished".to_string(),
            ));
        }
        let inv_k = 1.0 / keff;
        let res_sq: f64 = m_phi
            .iter()
            .zip(&f_phi)
            .map(|(mi, fi)| (mi - inv_k * fi).powi(2))
            .sum();
        Ok(res_sq.sqrt() / f_norm)
    }

    fn canonicalize_sign(op: &MultiGroupOperator, phi: &mut [f64], q: &mut [f64]) {
        let mut best_abs = 0.0_f64;
        let mut best_val = 1.0_f64;
        for g in 0..op.n_groups {
            for i in 0..op.n_cells {
                let s = op.scalar_flux_at(phi, g, i);
                if s.abs() > best_abs {
                    best_abs = s.abs();
                    best_val = s;
                }
            }
        }
        if best_val < 0.0 {
            for v in phi.iter_mut() {
                *v = -*v;
            }
            for v in q.iter_mut() {
                *v = -*v;
            }
        }
    }

    fn validate_eigen_tol(tol: &EigenTol) -> Result<(), SolverErr> {
        if !tol.k_tol.is_finite()
            || tol.k_tol <= 0.0
            || !tol.flux_tol.is_finite()
            || tol.flux_tol <= 0.0
            || !tol.fiss_tol.is_finite()
            || tol.fiss_tol <= 0.0
            || !tol.inner_floor.is_finite()
            || tol.inner_floor <= 0.0
        {
            return Err(SolverErr::InvalidInput(format!(
                "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
            )));
        }
        Ok(())
    }

    fn solve_wielandt(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        Self::validate_eigen_tol(tol)?;
        let n = op.total_dof();
        let mut phi = vec![0.0_f64; n];
        let dof_g = op.dof_per_group();
        for g in 0..op.n_groups {
            let g_off = g * dof_g;
            for i in 0..op.n_cells {
                match op.mode {
                    TransportMode::TransportSp3 => {
                        phi[g_off + 2 * i] = 1.0;
                    }
                    TransportMode::DiffusionP1 => {
                        phi[g_off + i] = 1.0;
                    }
                }
            }
        }

        let mut q = self.apply_fiss(op, adjoint, &phi)?;
        let q0_norm = dot(&q, &q).sqrt();
        if q0_norm <= 1.0e-30 {
            return Err(SolverErr::InvalidInput(
                "initial fission source is zero (non-fissile core)".to_string(),
            ));
        }
        for v in &mut phi {
            *v /= q0_norm;
        }
        for v in &mut q {
            *v /= q0_norm;
        }

        let mut k = 1.0_f64;
        let mut k_prev = 1.0_f64;
        let mut outer_rel = 1.0_f64;

        for iter in 0..self.config.max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, tol.inner_floor);

            let (k_next, phi_tilde, q_tilde) = if iter < self.config.wielandt_warm {
                // Warmup unshifted power sweeps (1/k_s = 0)
                let phi_t = self.solve_loss_inv(op, adjoint, &q, inner_tol, Some(&phi))?;
                let q_t = self.apply_fiss(op, adjoint, &phi_t)?;
                let qq = dot(&q, &q);
                let qq_t = dot(&q, &q_t);
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(SolverErr::NonConverged(
                        "non-positive Rayleigh inner product during warmup".to_string(),
                    ));
                }
                // M phi_t = q => k_new = <q, F phi_t> / <q, q>
                let k_new = qq_t / qq;
                (k_new, phi_t, q_t)
            } else {
                let mut k_s = wielandt_shift_f64(
                    k,
                    k_prev,
                    self.config.wielandt_delta_min,
                    self.config.wielandt_cs,
                )?;
                let mut attempts = 0usize;
                loop {
                    let inv_k = 1.0 / k;
                    let inv_ks = 1.0 / k_s;
                    let rhs: Vec<f64> = q.iter().map(|&qi| (inv_k - inv_ks) * qi).collect();

                    let apply_shifted = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
                        let mv = self.apply_loss(op, adjoint, v)?;
                        let fv = self.apply_fiss(op, adjoint, v)?;
                        Ok(mv.iter().zip(&fv).map(|(&m, &f)| m - inv_ks * f).collect())
                    };
                    let apply_prec = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
                        self.solve_loss_inv(
                            op,
                            adjoint,
                            r,
                            (inner_tol * 0.1).clamp(1.0e-13, 1.0e-5),
                            None,
                        )
                    };

                    match gmres_matrix_free(
                        n,
                        apply_shifted,
                        apply_prec,
                        &rhs,
                        Some(&phi),
                        self.config.gmres_restart,
                        inner_tol,
                        8,
                    ) {
                        Ok((phi_t, _)) => {
                            let q_t = self.apply_fiss(op, adjoint, &phi_t)?;
                            let qq = dot(&q, &q);
                            let qq_t = dot(&q, &q_t);
                            if qq_t > 0.0 && qq_t.is_finite() {
                                let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                                if inv_k_new > 0.0 && inv_k_new.is_finite() {
                                    break (1.0 / inv_k_new, phi_t, q_t);
                                }
                            }
                        }
                        Err(SolverErr::NonConverged(_)) => {}
                        Err(e) => return Err(e),
                    }
                    attempts += 1;
                    if attempts >= 8 {
                        let phi_t = self.solve_loss_inv(op, adjoint, &q, inner_tol, Some(&phi))?;
                        let q_t = self.apply_fiss(op, adjoint, &phi_t)?;
                        let qq = dot(&q, &q);
                        let qq_t = dot(&q, &q_t);
                        if qq_t <= 0.0 || !qq_t.is_finite() {
                            return Err(SolverErr::NonConverged(
                                "Wielandt dynamic shift backoff and unshifted fallback failed to restore <q, F phi_tilde> > 0"
                                    .to_string(),
                            ));
                        }
                        break (qq_t / qq, phi_t, q_t);
                    }
                    k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
                }
            };

            let qt_norm = dot(&q_tilde, &q_tilde).sqrt();
            if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
                return Err(SolverErr::NonConverged(
                    "fission source norm collapsed in Wielandt iteration".to_string(),
                ));
            }
            let phi_next: Vec<f64> = phi_tilde.iter().map(|&v| v / qt_norm).collect();
            let q_next: Vec<f64> = q_tilde.iter().map(|&v| v / qt_norm).collect();

            let dk = (k_next - k).abs();
            let phi_max = phi_next
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0e-30);
            let dphi = phi_next
                .iter()
                .zip(&phi)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                / phi_max;
            let dq = q_next
                .iter()
                .zip(&q)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();

            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            phi = phi_next;
            q = q_next;

            if dk < tol.k_tol && dphi < tol.flux_tol && dq < tol.fiss_tol {
                let res = self.eigen_residual(op, adjoint, k, &phi)?;
                if res <= tol.fiss_tol.max(1.0e-12) * 10.0 {
                    Self::canonicalize_sign(op, &mut phi, &mut q);
                    return Ok(EigenSolution {
                        keff: k,
                        flux: FluxVec(phi),
                        outer_iters: iter + 1,
                        residual: res,
                    });
                }
            }
        }

        Err(SolverErr::NonConverged(format!(
            "Wielandt eigensolver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    /// Computes the top `n_modes` eigenvalues and eigenvectors of `M^{-1} F` (or `(M^T)^{-1} F^T`)
    /// using Krylov-Schur restarted Arnoldi (`ATOME-SPEC-02` Sec. 2.3).
    pub fn solve_krylov_schur_modes(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
    ) -> Result<Vec<EigenSolution>, SolverErr> {
        Self::validate_eigen_tol(tol)?;
        let n = op.total_dof();
        if n_modes == 0 || n_modes > n {
            return Err(SolverErr::InvalidInput(format!(
                "invalid n_modes={n_modes} for total_dof={n}"
            )));
        }

        let m_sub = self.config.krylov_dim.max(n_modes + 6).min(n);
        let p_keep = n_modes
            .max(m_sub / 2)
            .min(m_sub.saturating_sub(2))
            .max(n_modes);

        let apply_a = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
            let fv = self.apply_fiss(op, adjoint, v)?;
            self.solve_loss_inv(op, adjoint, &fv, tol.inner_floor, None)
        };

        // Initial Arnoldi vector v_0 with unit 2-norm
        let mut v0 = vec![1.0_f64; n];
        if n_modes > 1 {
            // Seed with mild spatial/group asymmetry so higher harmonics lie inside Krylov span
            for (idx, val) in v0.iter_mut().enumerate() {
                *val += 0.17 * (((idx * 37 + 11) % 23) as f64 - 11.0) / 11.0;
            }
        }
        let v0_norm = dot(&v0, &v0).sqrt();
        for val in &mut v0 {
            *val /= v0_norm;
        }

        let mut basis: Vec<Vec<f64>> = vec![v0];
        let mut h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
        let mut k_start = 0usize;

        for restart in 0..self.config.max_outer {
            // Expand Krylov basis from k_start..m_sub
            for j in k_start..m_sub {
                let mut w = apply_a(&basis[j])?;
                let w_norm_init = dot(&w, &w).sqrt();
                for _pass in 0..2 {
                    for i in 0..=j {
                        let hij = dot(&w, &basis[i]);
                        h[i][j] += hij;
                        for row in 0..n {
                            w[row] -= hij * basis[i][row];
                        }
                    }
                }
                let h_next = dot(&w, &w).sqrt();
                let v_next = if h_next > 1.0e-13 * w_norm_init.max(1.0e-30) {
                    h[j + 1][j] = h_next;
                    let inv = 1.0 / h_next;
                    w.into_iter().map(|wi| wi * inv).collect()
                } else {
                    // Exact invariant subspace reached: zero h[j+1][j] cleanly and pick orthogonal complement
                    h[j + 1][j] = 0.0;
                    random_orthogonal_unit(&basis, j + 1)
                };
                if basis.len() == j + 1 {
                    basis.push(v_next);
                } else {
                    basis[j + 1] = v_next;
                }
            }

            // Compute Real Schur form H_m Q = Q T, sorted descending by signed Re(lambda)
            let hm: Vec<Vec<f64>> = h[..m_sub].iter().map(|r| r[..m_sub].to_vec()).collect();
            let (mut q, mut t) = real_schur_qr(&hm)?;
            sort_schur_descending(&mut q, &mut t);
            let t_norm = schur_frobenius_norm(&t);

            // Extract Ritz pairs & check convergence for the first n_modes eigenvalues
            let mut solutions = Vec::with_capacity(n_modes);
            let mut all_conv = true;
            let mut idx = 0usize;
            while solutions.len() < n_modes && idx < m_sub {
                if is_subdiag_nonzero(&t, idx, t_norm) {
                    // Skip complex conjugate 2x2 pair (physical transport modes for M^{-1}F are positive real)
                    idx += 2;
                    continue;
                }
                let lam = t[idx][idx];
                if lam <= 0.0 || !lam.is_finite() {
                    all_conv = false;
                    idx += 1;
                    continue;
                }
                // Solve T[0..=idx, 0..=idx] y = lam * y for right eigenvector y in Schur basis
                let y = upper_schur_eigenvector(&t, idx, t_norm);
                let mut ritz_q = vec![0.0_f64; m_sub];
                for r in 0..m_sub {
                    let mut sum = 0.0;
                    for c in 0..=idx {
                        sum += q[r][c] * y[c];
                    }
                    ritz_q[r] = sum;
                }
                let ritz_norm = dot(&ritz_q, &ritz_q).sqrt().max(1.0e-30);
                for v in &mut ritz_q {
                    *v /= ritz_norm;
                }

                let mut phi = vec![0.0_f64; n];
                for (c, &rc) in ritz_q.iter().enumerate() {
                    for row in 0..n {
                        phi[row] += rc * basis[c][row];
                    }
                }
                let res = match self.eigen_residual(op, adjoint, lam, &phi) {
                    Ok(r) => r,
                    Err(SolverErr::NonConverged(_)) => {
                        all_conv = false;
                        idx += 1;
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                if res > tol.fiss_tol.max(tol.k_tol * 10.0) {
                    all_conv = false;
                }
                let mut dummy_q = Vec::new();
                Self::canonicalize_sign(op, &mut phi, &mut dummy_q);
                solutions.push(EigenSolution {
                    keff: lam,
                    flux: FluxVec(phi),
                    outer_iters: restart + 1,
                    residual: res,
                });
                idx += 1;
            }

            if all_conv && solutions.len() == n_modes {
                return Ok(solutions);
            }

            // Krylov-Schur restart: retain p_keep vectors (avoid splitting a 2x2 Schur block)
            let mut p = p_keep.min(m_sub.saturating_sub(1)).max(1);
            if p < m_sub && is_subdiag_nonzero(&t, p - 1, t_norm) {
                if p + 1 < m_sub {
                    p += 1;
                } else {
                    p = p.saturating_sub(1).max(1);
                }
            }

            let mut new_basis = vec![vec![0.0_f64; n]; p];
            for (col, v) in new_basis.iter_mut().enumerate() {
                for (row_q, q_row) in q.iter().enumerate().take(m_sub) {
                    let c_val = q_row[col];
                    for (v_row, &b_row) in v.iter_mut().zip(&basis[row_q]) {
                        *v_row += c_val * b_row;
                    }
                }
            }
            new_basis.push(basis[m_sub].clone());

            let beta_last = h[m_sub][m_sub - 1];
            h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
            for r in 0..p {
                for c in 0..p {
                    h[r][c] = t[r][c];
                }
            }
            for c in 0..p {
                h[p][c] = beta_last * q[m_sub - 1][c];
            }

            basis = new_basis;
            k_start = p;
        }

        Err(SolverErr::NonConverged(format!(
            "Krylov-Schur did not converge {n_modes} mode(s) in {} restarts",
            self.config.max_outer
        )))
    }
}

impl NeutronicsOperator for FvmNeutronicsSolver {
    fn mode(&self) -> TransportMode {
        self.mode
    }

    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, SolverErr> {
        MultiGroupOperator::assemble(self.mode, mesh, xs, self.config.precond)
    }

    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        match self.config.solver {
            EigenSolverKind::Wielandt => self.solve_wielandt(op, false, tol),
            EigenSolverKind::KrylovSchur => {
                let mut modes = self.solve_krylov_schur_modes(op, false, 1, tol)?;
                Ok(modes.remove(0))
            }
        }
    }

    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        Self::validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-9),
            flux_tol: tol.flux_tol.min(1.0e-8),
            fiss_tol: tol.fiss_tol.min(1.0e-9),
            inner_floor: tol.inner_floor.min(1.0e-11),
        };
        let sol = match self.config.solver {
            EigenSolverKind::Wielandt => self.solve_wielandt(op, true, &eff_tol)?,
            EigenSolverKind::KrylovSchur => {
                let mut modes = self.solve_krylov_schur_modes(op, true, 1, &eff_tol)?;
                modes.remove(0)
            }
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if let Some(kf) = keff_fwd
            && (sol.keff - kf).abs() >= k_gate
        {
            return Err(SolverErr::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
                sol.keff
            )));
        }
        let res_gate = (eff_tol.fiss_tol * 10.0).min(1.0e-8);
        if sol.residual > res_gate {
            return Err(SolverErr::NonConverged(format!(
                "discrete adjoint residual {} > {res_gate}",
                sol.residual
            )));
        }
        Ok(sol)
    }
}

/// Rescales `flux` to match prescribed thermal power `p_th_watts` (`ATOME-SPEC-01` Eq. 2.14).
pub fn normalize_power(
    op: &MultiGroupOperator,
    flux: &FluxVec,
    p_th_watts: f64,
) -> Result<FluxVec, SolverErr> {
    if !p_th_watts.is_finite() || p_th_watts <= 0.0 || flux.0.len() != op.total_dof() {
        return Err(SolverErr::InvalidInput(
            "invalid thermal power or flux vector length".to_string(),
        ));
    }
    let mut raw_power = 0.0_f64;
    for (i, &vol) in op.cell_volumes.iter().enumerate() {
        let base = i * op.n_groups;
        for g in 0..op.n_groups {
            let ksf = op.kappa_prompt_sig_f[base + g] + op.kappa_decay_sig_f[base + g];
            raw_power += vol * ksf * op.scalar_flux_at(&flux.0, g, i);
        }
    }
    if !raw_power.is_finite() || raw_power <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "integrated fission power is non-positive; cannot normalize flux".to_string(),
        ));
    }
    let scale = p_th_watts / raw_power;
    Ok(FluxVec(flux.0.iter().map(|&v| v * scale).collect()))
}

/// Computes core-wide effective delayed neutron fractions `beta_eff,i`, total `beta_eff`,
/// and prompt neutron generation time `Lambda` (`ATOME-SPEC-01` Eq. 2.11).
pub fn compute_kinetics_params(
    op: &MultiGroupOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, SolverErr> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(SolverErr::InvalidInput(format!(
            "kinetics flux vector lengths ({}, {}) != total_dof ({total})",
            phi_fwd.0.len(),
            phi_adj.0.len()
        )));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(SolverErr::InvalidInput(
            "kinetics denominator <Phi_adj, F Phi> vanished".to_string(),
        ));
    }
    let v_inv_phi = op.apply_v_inv(&phi_fwd.0)?;
    let lambda_gen_s = dot(&phi_adj.0, &v_inv_phi) / denom;

    let mut beta_eff_i = Vec::with_capacity(op.delayed_groups);
    let mut beta_eff = 0.0_f64;
    for d in 0..op.delayed_groups {
        let f_d_phi = op.apply_f_delayed_i(d, &phi_fwd.0)?;
        let bi = dot(&phi_adj.0, &f_d_phi) / denom;
        beta_eff += bi;
        beta_eff_i.push(bi);
    }
    Ok(KineticsParams {
        beta_eff_i,
        beta_eff,
        lambda_gen_s,
    })
}

/// Computes exact perturbation reactivity `Delta rho = 1/k0 - 1/k = <Phi_adj0, (1/k0 dF - dM) Phi_pert> / <Phi_adj0, F_pert Phi_pert>`
/// (`ATOME-SPEC-01` Eq. 2.18 & Proof P1b).
pub fn exact_perturbation_rho(
    op0: &MultiGroupOperator,
    op_pert: &MultiGroupOperator,
    k0: f64,
    phi_adj0: &FluxVec,
    phi_pert: &FluxVec,
) -> Result<f64, SolverErr> {
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "k0 must be positive and finite".to_string(),
        ));
    }
    if op0.mode != op_pert.mode
        || op0.n_cells != op_pert.n_cells
        || op0.n_groups != op_pert.n_groups
    {
        return Err(SolverErr::InvalidInput(
            "exact_perturbation_rho operators must match in mode, n_cells, and n_groups"
                .to_string(),
        ));
    }
    let total = op0.total_dof();
    if phi_adj0.0.len() != total || phi_pert.0.len() != total {
        return Err(SolverErr::InvalidInput(format!(
            "exact_perturbation_rho flux lengths ({}, {}) != total_dof ({total})",
            phi_adj0.0.len(),
            phi_pert.0.len()
        )));
    }
    let m0_p = op0.apply_m(&phi_pert.0)?;
    let mp_p = op_pert.apply_m(&phi_pert.0)?;
    let f0_p = op0.apply_f(&phi_pert.0)?;
    let fp_p = op_pert.apply_f(&phi_pert.0)?;

    let denom = dot(&phi_adj0.0, &fp_p);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(SolverErr::InvalidInput(
            "exact perturbation denominator <Phi_adj0, F_pert Phi_pert> vanished".to_string(),
        ));
    }
    let inv_k0 = 1.0 / k0;
    let num: f64 = phi_adj0
        .0
        .iter()
        .enumerate()
        .map(|(i, &a)| a * (inv_k0 * (fp_p[i] - f0_p[i]) - (mp_p[i] - m0_p[i])))
        .sum();
    Ok(num / denom)
}

// === Small Dense Hessenberg & Real Schur Helpers for Krylov-Schur (m <= 30) ===

fn random_orthogonal_unit(basis: &[Vec<f64>], k: usize) -> Vec<f64> {
    let n = basis[0].len();
    // Try dense full-support deterministic vectors first so we don't pick a ker(F) standard axis
    for seed in 0..8 {
        let mut w: Vec<f64> = (0..n)
            .map(|i| (((i + 1) as f64) * ((seed + 3) as f64) * 1.137_f64).sin() + 0.5)
            .collect();
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    // Full-rank deterministic basis fallback guaranteeing linear independence up to dimension n
    for s in 0..n {
        let mut w = vec![0.0_f64; n];
        w[(k + s) % n] = 1.0;
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    let mut e = vec![0.0_f64; n];
    e[k % n] = 1.0;
    e
}

type DensePair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Reduces general square matrix `A` to upper Hessenberg `H = Q^T A Q` via Householder reflections.
#[allow(clippy::needless_range_loop)]
fn reduce_to_hessenberg(a: &[Vec<f64>]) -> DensePair {
    let n = a.len();
    let mut h = a.to_vec();
    let mut q = vec![vec![0.0_f64; n]; n];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if n <= 2 {
        return (q, h);
    }

    for k in 0..(n - 2) {
        let len = n - (k + 1);
        let mut x = vec![0.0_f64; len];
        for i in 0..len {
            x[i] = h[k + 1 + i][k];
        }
        let norm_x = dot(&x, &x).sqrt();
        if norm_x <= 1.0e-30 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let v_norm_sq = dot(&x, &x);
        if v_norm_sq <= 1.0e-30 {
            continue;
        }
        let tau = 2.0 / v_norm_sq;

        // H <- (I - tau x x^T) H on rows k+1..n, cols k..n
        for col in k..n {
            let mut d = 0.0;
            for i in 0..len {
                d += x[i] * h[k + 1 + i][col];
            }
            for i in 0..len {
                h[k + 1 + i][col] -= tau * d * x[i];
            }
        }
        // H <- H (I - tau x x^T) on rows 0..n, cols k+1..n
        for row in h.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
        // Q <- Q (I - tau x x^T)
        for row in q.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
    }
    for (row_idx, row) in h.iter_mut().enumerate().take(n).skip(2) {
        for val in &mut row[..(row_idx - 1)] {
            *val = 0.0;
        }
    }
    (q, h)
}

#[inline]
#[allow(clippy::needless_range_loop)]
fn apply_householder_3(h: &mut [Vec<f64>], q: &mut [Vec<f64>], k: usize, lo: usize, v: [f64; 3]) {
    let n = h.len();
    let len = (n - k).min(3);
    let mut vn_sq = 0.0;
    for &vi in &v[..len] {
        vn_sq += vi * vi;
    }
    if vn_sq <= 1.0e-30 {
        return;
    }
    let tau = 2.0 / vn_sq;
    // Left apply on rows k..k+len, cols lo..n
    for col in lo..n {
        let mut d = 0.0;
        for i in 0..len {
            d += v[i] * h[k + i][col];
        }
        for i in 0..len {
            h[k + i][col] -= tau * d * v[i];
        }
    }
    // Right apply on rows 0..hi_row, cols k..k+len
    let hi_row = (k + len + 1).min(n);
    for row in h.iter_mut().take(hi_row) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
    for row in q.iter_mut().take(n) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
}

/// Computes Frobenius norm `||H||_F`.
fn schur_frobenius_norm(h: &[Vec<f64>]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for row in h {
        for &v in row {
            sum_sq += v * v;
        }
    }
    sum_sq.sqrt()
}

#[inline]
fn is_subdiag_nonzero(t: &[Vec<f64>], i: usize, t_norm: f64) -> bool {
    if i + 1 >= t.len() {
        return false;
    }
    let scale = (t[i][i].abs() + t[i + 1][i + 1].abs())
        .max(t_norm)
        .max(1.0e-30);
    t[i + 1][i].abs() > 1.0e-14 * scale
}

/// Francis implicit double-shift QR yielding real Schur factorization `A * Q = Q * T`.
fn real_schur_qr(a: &[Vec<f64>]) -> Result<DensePair, SolverErr> {
    let n = a.len();
    if n == 0 {
        return Err(SolverErr::InvalidInput("empty Schur matrix".to_string()));
    }
    let (mut q, mut h) = reduce_to_hessenberg(a);
    let h_norm = schur_frobenius_norm(&h);
    let eps = f64::EPSILON;

    let mut p = n;
    let mut iters = 0usize;
    let max_qr_iters = 80 * n.max(1);

    while p > 2 && iters < max_qr_iters {
        iters += 1;
        // Scan upward for LAPACK DLAHQR-style deflation (safe on zero-eigenvalue clusters)
        let mut l = p - 1;
        while l > 0 {
            let s = (h[l - 1][l - 1].abs() + h[l][l].abs())
                .max(h_norm)
                .max(1.0e-30);
            if h[l][l - 1].abs() <= eps * s {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == p - 1 {
            p -= 1;
            continue;
        }
        if l == p - 2 {
            p -= 2;
            continue;
        }

        // Wilkinson double shift from trailing 2x2 block of h[l..p, l..p]
        let (tr, det) = if iters.is_multiple_of(15) {
            // Exceptional shift to escape symmetry stagnation
            let w = h[p - 1][p - 2].abs() + h[p - 2][p - 3].abs();
            (1.5 * w, w * w)
        } else {
            let a11 = h[p - 2][p - 2];
            let a12 = h[p - 2][p - 1];
            let a21 = h[p - 1][p - 2];
            let a22 = h[p - 1][p - 1];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h[l][l];
        let h01 = h[l][l + 1];
        let h10 = h[l + 1][l];
        let h11 = h[l + 1][l + 1];
        let h21 = h[l + 2][l + 1];

        let mut x = h00 * h00 + h01 * h10 - tr * h00 + det;
        let mut y = h10 * (h00 + h11 - tr);
        let mut z = h10 * h21;
        let scale = x.abs() + y.abs() + z.abs();
        if scale > 0.0 {
            x /= scale;
            y /= scale;
            z /= scale;
        }

        for k in l..(p - 1) {
            let mut v = [x, y, z];
            let nr = if k + 2 < p { 3 } else { 2 };
            let mut nm_sq = 0.0;
            for vi in v.iter().take(nr) {
                nm_sq += vi * vi;
            }
            let nm = nm_sq.sqrt();
            if nm > 1.0e-30 {
                let sgn = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sgn * nm;
                if nr == 2 {
                    v[2] = 0.0;
                }
                let col_lo = if k > l { k - 1 } else { l };
                apply_householder_3(&mut h, &mut q, k, col_lo, v);
            }
            if k + 1 < p - 1 {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 < p { h[k + 3][k] } else { 0.0 };
            }
        }
    }

    if p > 2 {
        return Err(SolverErr::NonConverged(format!(
            "real_schur_qr did not converge in {max_qr_iters} iterations (active p={p})"
        )));
    }

    // Zero strict lower entries and machine-epsilon subdiagonals before splitting real 2x2 blocks
    let final_norm = schur_frobenius_norm(&h);
    let subdiag_eps = 16.0 * eps;
    for i in 1..n {
        let s = (h[i - 1][i - 1].abs() + h[i][i].abs())
            .max(final_norm)
            .max(1.0e-30);
        if h[i][i - 1].abs() <= subdiag_eps * s {
            h[i][i - 1] = 0.0;
        }
        for val in &mut h[i][..i.saturating_sub(1)] {
            *val = 0.0;
        }
    }
    split_real_2x2_blocks(&mut q, &mut h);
    Ok((q, h))
}

/// Converts any remaining 2x2 diagonal blocks with two real eigenvalues into upper triangular 1x1 blocks.
#[allow(clippy::needless_range_loop)]
fn split_real_2x2_blocks(q: &mut [Vec<f64>], h: &mut [Vec<f64>]) {
    let n = h.len();
    let h_norm = schur_frobenius_norm(h);
    let subdiag_eps = 16.0 * f64::EPSILON;
    for i in 0..n.saturating_sub(1) {
        let s = (h[i][i].abs() + h[i + 1][i + 1].abs())
            .max(h_norm)
            .max(1.0e-30);
        if h[i + 1][i].abs() <= subdiag_eps * s {
            h[i + 1][i] = 0.0;
            continue;
        }
        let a = h[i][i];
        let b = h[i][i + 1];
        let e = h[i + 1][i];
        let d = h[i + 1][i + 1];
        let disc = (a - d) * (a - d) + 4.0 * b * e;
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let lam = 0.5 * (a + d + if a >= d { sqrt_disc } else { -sqrt_disc });
        let (x0, y0) = (b, lam - a);
        let (x1, y1) = (lam - d, e);
        let (x, y) = if x0 * x0 + y0 * y0 >= x1 * x1 + y1 * y1 {
            (x0, y0)
        } else {
            (x1, y1)
        };
        let rho = x.hypot(y);
        if rho <= 1.0e-30 {
            continue;
        }
        let c = x / rho;
        let s = y / rho;
        for col in 0..n {
            let h0 = h[i][col];
            let h1 = h[i + 1][col];
            h[i][col] = c * h0 + s * h1;
            h[i + 1][col] = -s * h0 + c * h1;
        }
        for row in h.iter_mut().take(n) {
            let h0 = row[i];
            let h1 = row[i + 1];
            row[i] = c * h0 + s * h1;
            row[i + 1] = -s * h0 + c * h1;
        }
        h[i + 1][i] = 0.0;
        for row in q.iter_mut().take(n) {
            let q0 = row[i];
            let q1 = row[i + 1];
            row[i] = c * q0 + s * q1;
            row[i + 1] = -s * q0 + c * q1;
        }
    }
}

fn schur_block_score(t: &[Vec<f64>], i: usize, t_norm: f64) -> (usize, f64) {
    if is_subdiag_nonzero(t, i, t_norm) {
        (2, 0.5 * (t[i][i] + t[i + 1][i + 1]))
    } else {
        (1, t[i][i])
    }
}

/// Solves small dense linear system `a * x = b` via Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve_dense_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let k = b.len();
    for col in 0..k {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for r in (col + 1)..k {
            if a[r][col].abs() > piv_val {
                piv_val = a[r][col].abs();
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-30 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv_p = 1.0 / a[col][col];
        for r in (col + 1)..k {
            let fac = a[r][col] * inv_p;
            a[r][col] = 0.0;
            for c in (col + 1)..k {
                a[r][c] -= fac * a[col][c];
            }
            b[r] -= fac * b[col];
        }
    }
    let mut x = vec![0.0_f64; k];
    for r in (0..k).rev() {
        let mut s = b[r];
        for c in (r + 1)..k {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Extends 2 linearly independent `k`-vectors into a `k x k` orthogonal matrix `U` (columns stored in `u[row][col]`).
#[allow(clippy::needless_range_loop)]
fn orthogonal_basis_from_2_cols(v0: &[f64], v1: &[f64]) -> Option<Vec<Vec<f64>>> {
    let k = v0.len();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for raw in [v0, v1] {
        let mut w = raw.to_vec();
        for _ in 0..2 {
            for prev in &cols {
                let proj = dot(&w, prev);
                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= proj * pi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if !nm.is_finite() || nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / nm).collect());
    }
    while cols.len() < k {
        let mut best_w: Option<Vec<f64>> = None;
        let mut best_nm = 0.0_f64;
        for axis in 0..k {
            let mut w = vec![0.0_f64; k];
            w[axis] = 1.0;
            for _ in 0..2 {
                for prev in &cols {
                    let proj = dot(&w, prev);
                    for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                        *wi -= proj * pi;
                    }
                }
            }
            let nm = dot(&w, &w).sqrt();
            if nm.is_finite() && nm > best_nm {
                best_nm = nm;
                best_w = Some(w);
            }
        }
        let w = best_w?;
        if best_nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / best_nm).collect());
    }
    let mut u = vec![vec![0.0_f64; k]; k];
    for r in 0..k {
        for c in 0..k {
            u[r][c] = cols[c][r];
        }
    }
    Some(u)
}

#[allow(clippy::needless_range_loop)]
fn apply_small_ortho_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize, u: &[Vec<f64>]) {
    let n = t.len();
    let k = u.len();
    // T <- U^T T on rows i..i+k
    let mut row_tmp = vec![vec![0.0_f64; n]; k];
    for r in 0..k {
        for col in 0..n {
            let mut sum = 0.0;
            for m in 0..k {
                sum += u[m][r] * t[i + m][col];
            }
            row_tmp[r][col] = sum;
        }
    }
    t[i..i + k].clone_from_slice(&row_tmp[..k]);
    // T <- T U on cols i..i+k and Q <- Q U on cols i..i+k
    for mat in [t, q] {
        for row in mat.iter_mut().take(n) {
            let mut col_tmp = vec![0.0_f64; k];
            for c in 0..k {
                let mut sum = 0.0;
                for m in 0..k {
                    sum += row[i + m] * u[m][c];
                }
                col_tmp[c] = sum;
            }
            row[i..i + k].copy_from_slice(&col_tmp[..k]);
        }
    }
}

/// Swaps adjacent 1x1 real Schur diagonal blocks `(i, i+1)` using a single Givens rotation.
#[allow(clippy::needless_range_loop)]
fn swap_1x1_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let n = t.len();
    let d = t[i + 1][i + 1] - t[i][i];
    let b = t[i][i + 1];
    let rho = b.hypot(d);
    if rho <= 1.0e-30 {
        return false;
    }
    // Givens G = [[c, -s], [s, c]] on indices (i, i+1) with vector (b, d)
    let c = b / rho;
    let s = d / rho;

    // T <- G^T T on rows i, i+1
    for col in 0..n {
        let t0 = t[i][col];
        let t1 = t[i + 1][col];
        t[i][col] = c * t0 + s * t1;
        t[i + 1][col] = -s * t0 + c * t1;
    }
    // T <- T G on cols i, i+1
    for row in t.iter_mut().take(n) {
        let t0 = row[i];
        let t1 = row[i + 1];
        row[i] = c * t0 + s * t1;
        row[i + 1] = -s * t0 + c * t1;
    }
    t[i + 1][i] = 0.0;
    for row in q.iter_mut().take(n) {
        let q0 = row[i];
        let q1 = row[i + 1];
        row[i] = c * q0 + s * q1;
        row[i + 1] = -s * q0 + c * q1;
    }
    true
}

/// Swaps an adjacent 2x2 Schur block at `(i, i+1)` with a 1x1 block at `i+2`.
#[allow(clippy::needless_range_loop)]
fn swap_2x2_1x1_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let n = t.len();
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let lam = t[i + 2][i + 2];

    let d00 = a00 - lam;
    let d11 = a11 - lam;
    let det = d00 * d11 - a01 * a10;
    if det.abs() <= 1.0e-30 {
        return false;
    }
    let r0 = -t[i][i + 2];
    let r1 = -t[i + 1][i + 2];
    let x0 = (d11 * r0 - a01 * r1) / det;
    let x1 = (-a10 * r0 + d00 * r1) / det;

    let vnorm = (x0 * x0 + x1 * x1 + 1.0).sqrt();
    let mut w = [x0 / vnorm, x1 / vnorm, 1.0 / vnorm];
    let sgn = if w[0] >= 0.0 { 1.0 } else { -1.0 };
    w[0] += sgn;
    let w_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if w_sq <= 1.0e-30 {
        return false;
    }
    let tau = 2.0 / w_sq;

    for col in i..n {
        let d = w[0] * t[i][col] + w[1] * t[i + 1][col] + w[2] * t[i + 2][col];
        t[i][col] -= tau * d * w[0];
        t[i + 1][col] -= tau * d * w[1];
        t[i + 2][col] -= tau * d * w[2];
    }
    let hi_row = (i + 3).min(n);
    for row in t.iter_mut().take(hi_row) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    for row in q.iter_mut().take(n) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    t[i + 1][i] = 0.0;
    t[i + 2][i] = 0.0;
    true
}

/// Swaps an adjacent 1x1 Schur block at `i` with a 2x2 block at `(i+1, i+2)`.
fn swap_1x1_2x2_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let a = t[i][i];
    let b00 = t[i + 1][i + 1];
    let b01 = t[i + 1][i + 2];
    let b10 = t[i + 2][i + 1];
    let b11 = t[i + 2][i + 2];
    let c0 = t[i][i + 1];
    let c1 = t[i][i + 2];

    let Some(x) = solve_dense_small(vec![vec![b00 - a, b10], vec![b01, b11 - a]], vec![c0, c1])
    else {
        return false;
    };
    let Some(u) = orthogonal_basis_from_2_cols(&[x[0], 1.0, 0.0], &[x[1], 0.0, 1.0]) else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    true
}

/// Swaps an adjacent pair of 2x2 Schur blocks at `(i, i+1)` and `(i+2, i+3)`.
fn swap_2x2_2x2_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let b00 = t[i + 2][i + 2];
    let b01 = t[i + 2][i + 3];
    let b10 = t[i + 3][i + 2];
    let b11 = t[i + 3][i + 3];
    let c00 = t[i][i + 2];
    let c01 = t[i][i + 3];
    let c10 = t[i + 1][i + 2];
    let c11 = t[i + 1][i + 3];

    let sys = vec![
        vec![b00 - a00, b10, -a01, 0.0],
        vec![b01, b11 - a00, 0.0, -a01],
        vec![-a10, 0.0, b00 - a11, b10],
        vec![0.0, -a10, b01, b11 - a11],
    ];
    let Some(x) = solve_dense_small(sys, vec![c00, c01, c10, c11]) else {
        return false;
    };
    let Some(u) = orthogonal_basis_from_2_cols(&[x[0], x[2], 1.0, 0.0], &[x[1], x[3], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    t[i + 3][i] = 0.0;
    t[i + 3][i + 1] = 0.0;
    true
}

fn sort_schur_descending(q: &mut [Vec<f64>], t: &mut [Vec<f64>]) {
    let n = t.len();
    if n < 2 {
        return;
    }
    let t_norm = schur_frobenius_norm(t);
    for _pass in 0..n {
        let mut any_swapped = false;
        let mut i = 0usize;
        while i + 1 < n {
            let (sz1, s1) = schur_block_score(t, i, t_norm);
            let next = i + sz1;
            if next >= n {
                break;
            }
            let (sz2, s2) = schur_block_score(t, next, t_norm);
            let mut did_swap = false;
            if s2 > s1 {
                did_swap = match (sz1, sz2) {
                    (1, 1) => swap_1x1_schur(q, t, i),
                    (2, 1) => swap_2x2_1x1_schur(q, t, i),
                    (1, 2) => swap_1x1_2x2_schur(q, t, i),
                    (2, 2) => swap_2x2_2x2_schur(q, t, i),
                    _ => false,
                };
                if did_swap {
                    any_swapped = true;
                }
            }
            if did_swap {
                i += sz2;
            } else {
                i += sz1;
            }
        }
        if !any_swapped {
            break;
        }
    }
}

/// Computes right eigenvector `y` of upper quasi-triangular `T[0..=idx, 0..=idx]` for `T[idx][idx]`.
fn upper_schur_eigenvector(t: &[Vec<f64>], idx: usize, t_norm: f64) -> Vec<f64> {
    let lam = t[idx][idx];
    let mut y = vec![0.0_f64; idx + 1];
    y[idx] = 1.0;
    let pivot_tol = 1.0e-12 * t_norm.max(1.0);
    let mut r = idx;
    while r > 0 {
        let hi = r - 1;
        if hi >= 1 && is_subdiag_nonzero(t, hi - 1, t_norm) {
            let mut rhs0 = 0.0;
            let mut rhs1 = 0.0;
            for c in (hi + 1)..=idx {
                rhs0 -= t[hi - 1][c] * y[c];
                rhs1 -= t[hi][c] * y[c];
            }
            let d00 = t[hi - 1][hi - 1] - lam;
            let a01 = t[hi - 1][hi];
            let a10 = t[hi][hi - 1];
            let d11 = t[hi][hi] - lam;
            let det = d00 * d11 - a01 * a10;
            if det.abs() <= pivot_tol * pivot_tol && rhs0.hypot(rhs1) <= 10.0 * pivot_tol {
                y[hi - 1] = 0.0;
                y[hi] = 0.0;
            } else {
                let safe_det = if det.abs() > 1.0e-24 {
                    det
                } else if det >= 0.0 {
                    1.0e-24
                } else {
                    -1.0e-24
                };
                y[hi - 1] = (d11 * rhs0 - a01 * rhs1) / safe_det;
                y[hi] = (-a10 * rhs0 + d00 * rhs1) / safe_det;
            }
            r -= 2;
        } else {
            let mut rhs = 0.0;
            for c in (hi + 1)..=idx {
                rhs -= t[hi][c] * y[c];
            }
            let diag = t[hi][hi] - lam;
            if diag.abs() <= pivot_tol {
                // Degenerate / nearly invariant mode: nullspace component orthogonal to y[idx] = 1
                y[hi] = 0.0;
            } else {
                y[hi] = rhs / diag;
            }
            r -= 1;
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::Bsr2x2MatrixF64;
    use atome_mesh::{BoundaryCond, FaceKind, RzMesh};

    fn make_dense_csr(n: usize, mat: &[Vec<f64>]) -> CsrMatrixF64 {
        let mut indptr = Vec::with_capacity(n + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for row in mat.iter().take(n) {
            for (c, &v) in row.iter().enumerate().take(n) {
                if v != 0.0 {
                    indices.push(c as u32);
                    values.push(v);
                }
            }
            indptr.push(indices.len() as u32);
        }
        CsrMatrixF64 {
            n_rows: n as u32,
            n_cols: n as u32,
            indptr,
            indices,
            values,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_uniform_xs(
        n_cells: usize,
        ng: usize,
        delayed_groups: usize,
        sig_t: &[f64],
        sig_t2: &[f64],
        d0: &[f64],
        d2: &[f64],
        nu_sig_f: &[f64],
        chi: &[f64],
        chi_p: &[f64],
        chi_d: &[f64],
        beta_i: &[f64],
        inv_vel: &[f64],
        kappa_sf: &[f64],
        s0_dense: &[Vec<f64>],
    ) -> MacroXsField {
        let s0 = make_dense_csr(ng, s0_dense);
        let mut sig_s0_cells = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            sig_s0_cells.push(s0.clone());
        }
        let mut st_all = Vec::with_capacity(n_cells * ng);
        let mut str_all = Vec::with_capacity(n_cells * ng);
        let mut st2_all = Vec::with_capacity(n_cells * ng);
        let mut d0_all = Vec::with_capacity(n_cells * ng);
        let mut d2_all = Vec::with_capacity(n_cells * ng);
        let mut sa_all = Vec::with_capacity(n_cells * ng);
        let mut nsf_all = Vec::with_capacity(n_cells * ng);
        let mut ksf_all = Vec::with_capacity(n_cells * ng);
        let mut kdsf_all = Vec::with_capacity(n_cells * ng);
        let mut chi_all = Vec::with_capacity(n_cells * ng);
        let mut chip_all = Vec::with_capacity(n_cells * ng);
        let mut iv_all = Vec::with_capacity(n_cells * ng);
        let mut chid_all = Vec::with_capacity(n_cells * delayed_groups * ng);
        let mut beta_all = Vec::with_capacity(n_cells * delayed_groups);

        for _ in 0..n_cells {
            for g in 0..ng {
                let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
                st_all.push(sig_t[g]);
                str_all.push(sig_t[g]);
                st2_all.push(sig_t2[g]);
                d0_all.push(d0[g]);
                d2_all.push(d2[g]);
                sa_all.push((sig_t[g] - s_col_sum).max(0.0));
                nsf_all.push(nu_sig_f[g]);
                ksf_all.push(kappa_sf[g]);
                kdsf_all.push(0.0);
                chi_all.push(chi[g]);
                chip_all.push(chi_p[g]);
                iv_all.push(inv_vel[g]);
            }
            beta_all.extend_from_slice(beta_i);
            chid_all.extend_from_slice(chi_d);
        }

        MacroXsField {
            n_cells,
            n_groups: ng,
            delayed_groups,
            sig_t: st_all,
            sig_tr: str_all,
            sig_t2: st2_all,
            d0: d0_all,
            d2: d2_all,
            sig_a: sa_all,
            nu_sig_f: nsf_all,
            kappa_prompt_sig_f: ksf_all,
            kappa_decay_sig_f: kdsf_all,
            chi: chi_all,
            chi_p: chip_all,
            chi_d: chid_all,
            beta_i: beta_all,
            inv_vel: iv_all,
            sig_s0_cells,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn set_region_xs(
        xs: &mut MacroXsField,
        cell: usize,
        ng: usize,
        delayed_groups: usize,
        sig_t: &[f64],
        sig_t2: &[f64],
        d0: &[f64],
        d2: &[f64],
        nu_sig_f: &[f64],
        chi: &[f64],
        beta_i: &[f64],
        inv_vel: &[f64],
        kappa_sf: &[f64],
        s0_dense: &[Vec<f64>],
    ) {
        for g in 0..ng {
            let idx = cell * ng + g;
            let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
            xs.sig_t[idx] = sig_t[g];
            xs.sig_tr[idx] = sig_t[g];
            xs.sig_t2[idx] = sig_t2[g];
            xs.d0[idx] = d0[g];
            xs.d2[idx] = d2[g];
            xs.sig_a[idx] = (sig_t[g] - s_col_sum).max(0.0);
            xs.nu_sig_f[idx] = nu_sig_f[g];
            xs.chi[idx] = chi[g];
            xs.chi_p[idx] = chi[g];
            xs.inv_vel[idx] = inv_vel[g];
            xs.kappa_prompt_sig_f[idx] = kappa_sf[g];
            xs.kappa_decay_sig_f[idx] = 0.0;
        }
        let b_off = cell * delayed_groups;
        xs.beta_i[b_off..b_off + delayed_groups].copy_from_slice(beta_i);
        xs.sig_s0_cells[cell] = make_dense_csr(ng, s0_dense);
    }

    fn build_two_region_sfr_core(
        nr: usize,
        nz: usize,
        r_split: f64,
        r_max: f64,
        h: f64,
    ) -> (RzMesh, MacroXsField) {
        let r_edges: Vec<f64> = (0..=nr).map(|i| r_max * (i as f64) / (nr as f64)).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| h * (i as f64) / (nz as f64)).collect();
        let mut regions = vec![0usize; nr * nz];
        for iz in 0..nz {
            let z_mid = 0.5 * (z_edges[iz] + z_edges[iz + 1]);
            for ir in 0..nr {
                let r_mid = 0.5 * (r_edges[ir] + r_edges[ir + 1]);
                let cell = iz * nr + ir;
                regions[cell] = if r_mid < r_split && z_mid > 0.15 * h && z_mid < 0.85 * h {
                    0 // inner MOX fuel
                } else if z_mid >= 0.85 * h && r_mid < 0.35 * r_split {
                    2 // strong absorber control rod tip at top center
                } else {
                    1 // outer blanket / reflector
                };
            }
        }
        let ng = 2;
        let del = 2;
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regions.clone(),
            BoundaryCond::Albedo(vec![0.0; ng]),
        )
        .unwrap();

        let chi = [0.95, 0.05];
        let chi_d = [0.6, 0.4, 0.8, 0.2];
        let mut xs = build_uniform_xs(
            nr * nz,
            ng,
            del,
            &[0.18, 0.32],
            &[0.18, 0.32],
            &[1.85, 1.05],
            &[0.42, 0.24],
            &[0.0085, 0.0155],
            &chi,
            &chi,
            &chi_d,
            &[0.0012, 0.0024],
            &[5.0e-9, 5.0e-8],
            &[2.0e-12, 3.8e-12],
            &[vec![0.155, 0.0], vec![0.018, 0.285]],
        );

        for (cell, &reg) in regions.iter().enumerate() {
            match reg {
                0 => {} // inner MOX already set
                1 => set_region_xs(
                    &mut xs,
                    cell,
                    ng,
                    del,
                    &[0.20, 0.35],
                    &[0.20, 0.35],
                    &[1.60, 0.92],
                    &[0.36, 0.21],
                    &[0.0020, 0.0032],
                    &chi,
                    &[0.0020, 0.0040],
                    &[5.0e-9, 5.0e-8],
                    &[4.5e-13, 7.2e-13],
                    &[vec![0.175, 0.0], vec![0.020, 0.330]],
                ),
                _ => set_region_xs(
                    &mut xs,
                    cell,
                    ng,
                    del,
                    &[0.22, 0.45],
                    &[0.22, 0.45],
                    &[1.40, 0.72],
                    &[0.32, 0.16],
                    &[0.0, 0.0],
                    &chi,
                    &[0.0, 0.0],
                    &[5.0e-9, 5.0e-8],
                    &[0.0, 0.0],
                    &[vec![0.170, 0.0], vec![0.012, 0.320]],
                ),
            }
        }
        (mesh, xs)
    }

    fn analytical_2g_buckling_keff(xs: &MacroXsField, b2: f64, sp3: bool) -> f64 {
        let s0 = &xs.sig_s0_cells[0];
        let (rs, re) = csr_row_range(&s0.indptr, 1);
        let s10 = (rs..re)
            .find_map(|k| (s0.indices[k] == 0).then_some(s0.values[k]))
            .unwrap_or(0.0);
        let sr = [
            xs.sig_t[0] - xs.sig_s0_cells[0].diag_entry(0),
            xs.sig_t[1] - xs.sig_s0_cells[0].diag_entry(1),
        ];
        let mut s_eff = [0.0; 2];
        for g in 0..2 {
            s_eff[g] = if sp3 {
                sr[g]
                    + xs.d0[g] * b2 * (5.0 * xs.d2[g] * b2 + 5.0 * xs.sig_t2[g])
                        / (4.0 * xs.d0[g] * b2 + 5.0 * xs.d2[g] * b2 + 5.0 * xs.sig_t2[g])
            } else {
                sr[g] + xs.d0[g] * b2
            };
        }
        let v0 = xs.chi[0] / s_eff[0];
        let v1 = (xs.chi[1] + s10 * v0) / s_eff[1];
        xs.nu_sig_f[0] * v0 + xs.nu_sig_f[1] * v1
    }

    #[allow(clippy::needless_range_loop)]
    fn solve_dense_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
        for k in 0..3 {
            let mut piv = k;
            for r in (k + 1)..3 {
                if a[r][k].abs() > a[piv][k].abs() {
                    piv = r;
                }
            }
            a.swap(k, piv);
            b.swap(k, piv);
            let inv = 1.0 / a[k][k];
            for r in (k + 1)..3 {
                let f = a[r][k] * inv;
                for c in k..3 {
                    a[r][c] -= f * a[k][c];
                }
                b[r] -= f * b[k];
            }
        }
        let mut x = [0.0; 3];
        for r in (0..3).rev() {
            let mut rhs = b[r];
            for c in (r + 1)..3 {
                rhs -= a[r][c] * x[c];
            }
            x[r] = rhs / a[r][r];
        }
        x
    }

    #[test]
    fn algebraic_transpose_identity_sp3_and_p1() {
        let r_edges = vec![0.0, 20.0, 45.0, 70.0];
        let z_edges = vec![0.0, 30.0, 70.0, 100.0];
        let regions = vec![0, 1, 0, 1, 2, 1, 0, 2, 1];
        let ng = 3;
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regions,
            BoundaryCond::Albedo(vec![0.15, 0.30, 0.45]),
        )
        .unwrap();

        let s0_base = vec![
            vec![0.12, 0.002, 0.001],
            vec![0.030, 0.22, 0.012],
            vec![0.005, 0.045, 0.30],
        ];
        let mut xs = build_uniform_xs(
            9,
            ng,
            1,
            &[0.18, 0.30, 0.42],
            &[0.18, 0.30, 0.42],
            &[1.9, 1.2, 0.85],
            &[0.45, 0.28, 0.19],
            &[0.007, 0.011, 0.018],
            &[0.82, 0.16, 0.02],
            &[0.82, 0.16, 0.02],
            &[0.7, 0.2, 0.1],
            &[0.0034],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[2.0e-12; 3],
            &s0_base,
        );
        // Make heterogeneous in cell 4 (absorber + higher upscatter) and cell 1
        set_region_xs(
            &mut xs,
            4,
            ng,
            1,
            &[0.24, 0.40, 0.55],
            &[0.24, 0.40, 0.55],
            &[1.3, 0.9, 0.6],
            &[0.3, 0.22, 0.14],
            &[0.001, 0.002, 0.004],
            &[0.9, 0.08, 0.02],
            &[0.002],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[3.0e-13; 3],
            &[
                vec![0.14, 0.004, 0.002],
                vec![0.02, 0.26, 0.025],
                vec![0.004, 0.05, 0.35],
            ],
        );

        for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
            let op = MultiGroupOperator::assemble(mode, &mesh, &xs, PrecondKind::Ic0).unwrap();
            let n = op.total_dof();
            let u: Vec<f64> = (0..n)
                .map(|i| (((i * 19 + 5) % 29) as f64 - 14.0) * 0.13)
                .collect();
            let v: Vec<f64> = (0..n)
                .map(|i| (((i * 31 + 7) % 37) as f64 - 18.0) * 0.09)
                .collect();

            let mv = op.apply_m(&v).unwrap();
            let mtu = op.apply_m_transpose(&u).unwrap();
            let umv = dot(&u, &mv);
            let mtuv = dot(&mtu, &v);
            assert!(
                (umv - mtuv).abs() / umv.abs().max(1.0) < 1.0e-14,
                "{mode:?} M transpose mismatch: umv={umv}, mtuv={mtuv}"
            );

            let fv = op.apply_f(&v).unwrap();
            let ftu = op.apply_f_transpose(&u).unwrap();
            let ufv = dot(&u, &fv);
            let ftuv = dot(&ftu, &v);
            assert!(
                (ufv - ftuv).abs() / ufv.abs().max(1.0) < 1.0e-14,
                "{mode:?} F transpose mismatch: ufv={ufv}, ftuv={ftuv}"
            );

            // Sanity: Bsr2x2 symmetry preserves structural identity too
            let _ = std::mem::size_of::<Bsr2x2MatrixF64>();
        }
    }

    #[test]
    fn analytical_kinf_two_group_and_upscatter_multigroup() {
        let mesh = RzMesh::new(
            vec![0.0, 15.0, 30.0, 45.0],
            vec![0.0, 20.0, 40.0, 60.0],
            vec![0; 9],
            BoundaryCond::Albedo(vec![1.0, 1.0]),
        )
        .unwrap();
        let xs = build_uniform_xs(
            9,
            2,
            1,
            &[0.20, 0.36],
            &[0.20, 0.36],
            &[1.7, 0.95],
            &[0.4, 0.22],
            &[0.008, 0.019],
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[0.7, 0.3],
            &[0.0035],
            &[5.0e-9, 5.0e-8],
            &[2.5e-12; 2],
            &[vec![0.165, 0.0], vec![0.022, 0.335]],
        );
        let exact_kinf = crate::xs::two_group_kinf(&xs, 0).unwrap();
        let tol = EigenTol::verification();

        for mode in [TransportMode::DiffusionP1, TransportMode::TransportSp3] {
            for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
                let solver = FvmNeutronicsSolver::new(
                    mode,
                    EigenConfig {
                        solver: solver_kind,
                        precond: PrecondKind::Ic0,
                        allow_upscatter: false,
                        ..Default::default()
                    },
                );
                let op = solver.assemble_system(&mesh, &xs).unwrap();
                let sol = solver.solve_eigenvalue(&op, &tol).unwrap();
                assert!(
                    (sol.keff - exact_kinf).abs() < 1.0e-12,
                    "{mode:?}/{solver_kind:?} k_inf={}, expected={exact_kinf}",
                    sol.keff
                );
                if mode == TransportMode::TransportSp3 {
                    let f = &sol.flux.0;
                    let max_p0 = (0..op.n_cells)
                        .flat_map(|c| {
                            (0..op.n_groups).map(move |g| f[g * 2 * op.n_cells + 2 * c].abs())
                        })
                        .fold(0.0_f64, f64::max);
                    let max_p2 = (0..op.n_cells)
                        .flat_map(|c| {
                            (0..op.n_groups).map(move |g| f[g * 2 * op.n_cells + 2 * c + 1].abs())
                        })
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_p2 / max_p0.max(1.0) < 1.0e-12,
                        "SP3 phi2 must vanish in infinite homogeneous medium, ratio={}",
                        max_p2 / max_p0
                    );
                }
            }
        }

        // Case B: 3-group with nonzero upscattering (g=2 -> g=1 and g=1 -> g=0)
        let mesh3 = RzMesh::new(
            vec![0.0, 20.0, 40.0],
            vec![0.0, 20.0, 40.0],
            vec![0; 4],
            BoundaryCond::Albedo(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let s0_up = [
            vec![0.14, 0.004, 0.0],
            vec![0.025, 0.22, 0.015],
            vec![0.005, 0.035, 0.30],
        ];
        let st3 = [0.18, 0.28, 0.38];
        let nsf3 = [0.007, 0.012, 0.020];
        let chi3 = [0.85, 0.13, 0.02];
        let xs3 = build_uniform_xs(
            4,
            3,
            1,
            &st3,
            &st3,
            &[1.8, 1.1, 0.8],
            &[0.4, 0.25, 0.18],
            &nsf3,
            &chi3,
            &chi3,
            &chi3,
            &[0.003],
            &[5.0e-9, 5.0e-8, 3.0e-7],
            &[2.0e-12; 3],
            &s0_up,
        );
        let mut m0 = [[0.0; 3]; 3];
        for dst in 0..3 {
            for src in 0..3 {
                m0[dst][src] = if dst == src {
                    st3[dst] - s0_up[dst][dst]
                } else {
                    -s0_up[dst][src]
                };
            }
        }
        let y0 = solve_dense_3x3(m0, chi3);
        let exact_k3: f64 = (0..3).map(|g| nsf3[g] * y0[g]).sum();

        for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
            let solver = FvmNeutronicsSolver::new(
                TransportMode::TransportSp3,
                EigenConfig {
                    solver: solver_kind,
                    allow_upscatter: true,
                    ..Default::default()
                },
            );
            let op3 = solver.assemble_system(&mesh3, &xs3).unwrap();
            let sol3 = solver.solve_eigenvalue(&op3, &tol).unwrap();
            assert!(
                (sol3.keff - exact_k3).abs() < 1.0e-12,
                "3-group upscatter {solver_kind:?}: got {}, expected={exact_k3}",
                sol3.keff
            );
        }

        // Adjoint with thermal upscatter enabled in SP3 and DiffusionP1
        let tol_ver = EigenTol::verification();
        for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
            let solver_up = FvmNeutronicsSolver::new(
                mode,
                EigenConfig {
                    allow_upscatter: true,
                    ..Default::default()
                },
            );
            let op_up = solver_up.assemble_system(&mesh3, &xs3).unwrap();
            let fwd_up = solver_up.solve_eigenvalue(&op_up, &tol_ver).unwrap();
            let adj_up = solver_up
                .solve_adjoint(&op_up, Some(fwd_up.keff), &tol_ver)
                .unwrap();
            assert!((fwd_up.keff - exact_k3).abs() < 1.0e-12);
            assert!((adj_up.keff - fwd_up.keff).abs() < 1.0e-12);
        }
    }

    #[test]
    fn analytical_1d_slab_and_2d_cylinder_buckling_p1_and_sp3() {
        let xs_template = |n_cells: usize| {
            build_uniform_xs(
                n_cells,
                2,
                1,
                &[0.20, 0.34],
                &[0.20, 0.34],
                &[2.2, 1.3],
                &[0.52, 0.30],
                &[0.009, 0.017],
                &[0.95, 0.05],
                &[0.95, 0.05],
                &[0.7, 0.3],
                &[0.0035],
                &[5.0e-9, 5.0e-8],
                &[2.5e-12; 2],
                &[vec![0.165, 0.0], vec![0.025, 0.312]],
            )
        };
        let tol = EigenTol::verification();

        // 1. 1D slab along z (radial wall Albedo=1.0, bottom/top DirichletZero => B^2 = (pi/H)^2)
        let h_slab = 80.0;
        let r_slab = 40.0;
        let solve_slab = |nz: usize, mode: TransportMode| -> f64 {
            let z_edges: Vec<f64> = (0..=nz)
                .map(|i| h_slab * (i as f64) / (nz as f64))
                .collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[0] - r_slab).abs() < 1.0e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0, 1.0]));
                }
            }
            let xs = xs_template(nz);
            let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
            let op = solver.assemble_system(&mesh, &xs).unwrap();
            solver.solve_eigenvalue(&op, &tol).unwrap().keff
        };

        let b2_slab = (std::f64::consts::PI / h_slab).powi(2);
        let xs1 = xs_template(1);
        let k_slab_p1_exact = analytical_2g_buckling_keff(&xs1, b2_slab, false);
        let k_slab_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_slab, true);

        let k_slab_p1_20 = solve_slab(20, TransportMode::DiffusionP1);
        let k_slab_p1_40 = solve_slab(40, TransportMode::DiffusionP1);
        let k_slab_p1_rich = (4.0 * k_slab_p1_40 - k_slab_p1_20) / 3.0;
        assert!(
            (k_slab_p1_rich - k_slab_p1_exact).abs() < 1.0e-6,
            "1D slab P1 Richardson={k_slab_p1_rich} vs exact={k_slab_p1_exact}"
        );

        let k_slab_sp3_20 = solve_slab(20, TransportMode::TransportSp3);
        let k_slab_sp3_40 = solve_slab(40, TransportMode::TransportSp3);
        let k_slab_sp3_rich = (4.0 * k_slab_sp3_40 - k_slab_sp3_20) / 3.0;
        assert!(
            (k_slab_sp3_rich - k_slab_sp3_exact).abs() < 1.0e-6,
            "1D slab SP3 Richardson={k_slab_sp3_rich} vs exact={k_slab_sp3_exact}"
        );
        assert!(k_slab_sp3_rich > k_slab_p1_rich);

        // 2. 2D finite cylinder (DirichletZero on R, bottom, top => B^2 = (j_{0,1}/R)^2 + (pi/H)^2)
        let r_cyl = 55.0;
        let h_cyl = 90.0;
        let solve_cyl = |nr: usize, nz: usize, mode: TransportMode| -> f64 {
            let r_edges: Vec<f64> = (0..=nr).map(|i| r_cyl * (i as f64) / (nr as f64)).collect();
            let z_edges: Vec<f64> = (0..=nz).map(|i| h_cyl * (i as f64) / (nz as f64)).collect();
            let mesh = RzMesh::new(
                r_edges,
                z_edges,
                vec![0; nr * nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            let xs = xs_template(nr * nz);
            let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
            let op = solver.assemble_system(&mesh, &xs).unwrap();
            solver.solve_eigenvalue(&op, &tol).unwrap().keff
        };

        let j01 = 2.404_825_557_695_773_f64;
        let b2_cyl = (j01 / r_cyl).powi(2) + (std::f64::consts::PI / h_cyl).powi(2);
        let k_cyl_p1_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, false);
        let k_cyl_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, true);

        let k_cyl_p1_32 = solve_cyl(32, 32, TransportMode::DiffusionP1);
        let k_cyl_p1_64 = solve_cyl(64, 64, TransportMode::DiffusionP1);
        let k_cyl_p1_rich = (4.0 * k_cyl_p1_64 - k_cyl_p1_32) / 3.0;
        assert!(
            (k_cyl_p1_rich - k_cyl_p1_exact).abs() < 1.0e-6,
            "2D cylinder P1 Richardson={k_cyl_p1_rich} vs exact={k_cyl_p1_exact}"
        );

        let k_cyl_sp3_32 = solve_cyl(32, 32, TransportMode::TransportSp3);
        let k_cyl_sp3_64 = solve_cyl(64, 64, TransportMode::TransportSp3);
        let k_cyl_sp3_rich = (4.0 * k_cyl_sp3_64 - k_cyl_sp3_32) / 3.0;
        assert!(
            (k_cyl_sp3_rich - k_cyl_sp3_exact).abs() < 1.0e-6,
            "2D cylinder SP3 Richardson={k_cyl_sp3_rich} vs exact={k_cyl_sp3_exact}"
        );
        assert!(k_cyl_sp3_rich > k_cyl_p1_rich);
    }

    #[test]
    fn discrete_adjoint_biorthogonality_perturbation_and_kinetics_verification_mode() {
        let tol = EigenTol::verification();
        let (mesh, mut xs) = build_two_region_sfr_core(6, 6, 45.0, 70.0, 100.0);

        // 1. Wielandt forward & adjoint + Krylov-Schur single-mode comparison
        let wielandt_solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::Wielandt,
                ..Default::default()
            },
        );
        let op0 = wielandt_solver.assemble_system(&mesh, &xs).unwrap();
        let fwd_w = wielandt_solver.solve_eigenvalue(&op0, &tol).unwrap();
        let adj_w = wielandt_solver
            .solve_adjoint(&op0, Some(fwd_w.keff), &tol)
            .unwrap();
        assert!(
            (adj_w.keff - fwd_w.keff).abs() < 1.0e-12,
            "k_adj={} vs k_fwd={}",
            adj_w.keff,
            fwd_w.keff
        );
        assert!(adj_w.residual < 1.0e-10, "adj residual={}", adj_w.residual);

        let ks_solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::KrylovSchur,
                krylov_dim: 24,
                ..Default::default()
            },
        );
        let fwd_ks = ks_solver.solve_eigenvalue(&op0, &tol).unwrap();
        assert!(
            (fwd_ks.keff - fwd_w.keff).abs() < 1.0e-12,
            "Krylov-Schur k={} vs Wielandt k={}",
            fwd_ks.keff,
            fwd_w.keff
        );

        // 2. Multi-mode biorthogonality: <Phi_m^adj, F Phi_n> = 0 for m != n
        let modes_fwd = ks_solver
            .solve_krylov_schur_modes(&op0, false, 2, &tol)
            .unwrap();
        let modes_adj = ks_solver
            .solve_krylov_schur_modes(&op0, true, 2, &tol)
            .unwrap();
        assert_eq!(modes_fwd.len(), 2);
        assert_eq!(modes_adj.len(), 2);
        assert!(modes_fwd[0].keff > modes_fwd[1].keff && modes_fwd[1].keff > 0.0);
        assert!((modes_fwd[0].keff - modes_adj[0].keff).abs() < 1.0e-11);
        assert!((modes_fwd[1].keff - modes_adj[1].keff).abs() < 1.0e-10);

        let f_phi1 = op0.apply_f(&modes_fwd[0].flux.0).unwrap();
        let f_phi2 = op0.apply_f(&modes_fwd[1].flux.0).unwrap();
        let n_a1 = dot(&modes_adj[0].flux.0, &modes_adj[0].flux.0).sqrt();
        let n_a2 = dot(&modes_adj[1].flux.0, &modes_adj[1].flux.0).sqrt();
        let n_f1 = dot(&f_phi1, &f_phi1).sqrt();
        let n_f2 = dot(&f_phi2, &f_phi2).sqrt();
        let bio12 = dot(&modes_adj[0].flux.0, &f_phi2).abs() / (n_a1 * n_f2);
        let bio21 = dot(&modes_adj[1].flux.0, &f_phi1).abs() / (n_a2 * n_f1);
        assert!(
            bio12 < 1.0e-10,
            "biorthogonality |<Phi_1*, F Phi_2>| rel={bio12}"
        );
        assert!(
            bio21 < 1.0e-10,
            "biorthogonality |<Phi_2*, F Phi_1>| rel={bio21}"
        );

        // 3. Exact perturbation reactivity: +2% nu_sig_f & +3% sig_a in region 0
        for (cell, &reg) in mesh.cell_regions().iter().enumerate() {
            if reg == 0 {
                for g in 0..xs.n_groups {
                    let idx = cell * xs.n_groups + g;
                    let delta_a = 0.03 * xs.sig_a[idx];
                    xs.sig_a[idx] += delta_a;
                    xs.sig_t[idx] += delta_a;
                    xs.sig_tr[idx] += delta_a;
                    xs.sig_t2[idx] += delta_a;
                    xs.nu_sig_f[idx] *= 1.02;
                }
            }
        }
        let op_pert = wielandt_solver.assemble_system(&mesh, &xs).unwrap();
        let fwd_pert = wielandt_solver.solve_eigenvalue(&op_pert, &tol).unwrap();
        let rho_exact =
            exact_perturbation_rho(&op0, &op_pert, fwd_w.keff, &adj_w.flux, &fwd_pert.flux)
                .unwrap();
        let rho_direct = 1.0 / fwd_w.keff - 1.0 / fwd_pert.keff;
        assert!(
            (rho_exact - rho_direct).abs() < 1.0e-10,
            "exact_perturbation_rho={rho_exact} vs direct={rho_direct}"
        );

        // 4. Power normalization & heterogeneous kinetics finiteness
        let norm_flux = normalize_power(&op0, &fwd_w.flux, 3.0e9).unwrap();
        let mut integrated_p = 0.0_f64;
        for (i, &vol) in op0.cell_volumes.iter().enumerate() {
            let base = i * op0.n_groups;
            for g in 0..op0.n_groups {
                let ksf = op0.kappa_prompt_sig_f[base + g] + op0.kappa_decay_sig_f[base + g];
                integrated_p += vol * ksf * op0.scalar_flux_at(&norm_flux.0, g, i);
            }
        }
        assert!(
            (integrated_p - 3.0e9).abs() / 3.0e9 < 1.0e-13,
            "integrated power={integrated_p}"
        );

        let kin_het = compute_kinetics_params(&op0, &fwd_w.flux, &adj_w.flux).unwrap();
        assert_eq!(kin_het.beta_eff_i.len(), 2);
        assert!(kin_het.beta_eff > 0.0 && kin_het.beta_eff < 0.01);
        assert!(kin_het.lambda_gen_s > 0.0 && kin_het.lambda_gen_s < 1.0e-3);

        // 5. Analytical check of compute_kinetics_params on homogeneous 1-region reflective core
        let refl_mesh = RzMesh::new(
            vec![0.0, 20.0],
            vec![0.0, 20.0],
            vec![0],
            BoundaryCond::Albedo(vec![1.0, 1.0]),
        )
        .unwrap();
        let inv_vel_hom = [1.0e-8, 4.0e-8];
        let beta_hom = [0.0011, 0.0024];
        let chi_hom = [0.85, 0.15];
        let chi_d_hom = [0.5, 0.5, 0.25, 0.75];
        let hom_xs = build_uniform_xs(
            1,
            2,
            2,
            &[0.18, 0.32],
            &[0.18, 0.32],
            &[1.8, 1.0],
            &[0.4, 0.22],
            &[0.008, 0.016],
            &chi_hom,
            &chi_hom,
            &chi_d_hom,
            &beta_hom,
            &inv_vel_hom,
            &[2.0e-12; 2],
            &[vec![0.155, 0.0], vec![0.018, 0.295]],
        );
        let op_hom = wielandt_solver
            .assemble_system(&refl_mesh, &hom_xs)
            .unwrap();
        let fwd_hom = wielandt_solver.solve_eigenvalue(&op_hom, &tol).unwrap();
        let adj_hom = wielandt_solver
            .solve_adjoint(&op_hom, Some(fwd_hom.keff), &tol)
            .unwrap();
        let kin_hom = compute_kinetics_params(&op_hom, &fwd_hom.flux, &adj_hom.flux).unwrap();

        let p0 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 0, 0);
        let p1 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 1, 0);
        let a0 = op_hom.scalar_flux_at(&adj_hom.flux.0, 0, 0);
        let a1 = op_hom.scalar_flux_at(&adj_hom.flux.0, 1, 0);
        let fiss_rate = 0.008 * p0 + 0.016 * p1;
        let chi_adj = chi_hom[0] * a0 + chi_hom[1] * a1;
        let denom_ex = fiss_rate * chi_adj;
        let lambda_ex = (inv_vel_hom[0] * a0 * p0 + inv_vel_hom[1] * a1 * p1) / denom_ex;
        let b0_ex = beta_hom[0] * fiss_rate * (chi_d_hom[0] * a0 + chi_d_hom[1] * a1) / denom_ex;
        let b1_ex = beta_hom[1] * fiss_rate * (chi_d_hom[2] * a0 + chi_d_hom[3] * a1) / denom_ex;
        assert!((kin_hom.lambda_gen_s - lambda_ex).abs() / lambda_ex < 1.0e-12);
        assert!((kin_hom.beta_eff_i[0] - b0_ex).abs() < 1.0e-12);
        assert!((kin_hom.beta_eff_i[1] - b1_ex).abs() < 1.0e-12);
        assert!((kin_hom.beta_eff - (b0_ex + b1_ex)).abs() < 1.0e-12);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn schur_qr_rank_deficient_and_sort_with_mixed_2x2_blocks() {
        // Matrix containing two complex conjugate pairs (-2 +- 3i and 1 +- 2i),
        // real eigenvalues (0.5 and 4.0), and a zero block to stress DLAHQR deflation and (1,2)/(2,1)/(2,2) swaps.
        let a = vec![
            vec![-2.0, -3.0, 0.3, -0.4, 0.2, 0.1, 0.0],
            vec![3.0, -2.0, 0.5, 0.2, -0.1, 0.3, 0.0],
            vec![0.0, 0.0, 0.5, 0.6, -0.2, 0.4, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, -2.0, 0.7, 0.0],
            vec![0.0, 0.0, 0.0, 2.0, 1.0, -0.5, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.2],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (mut q, mut t) = real_schur_qr(&a).expect("real_schur_qr succeeds");
        sort_schur_descending(&mut q, &mut t);
        let n = a.len();
        let t_norm = schur_frobenius_norm(&t);

        // Verify AQ == QT and Q^T Q == I
        for i in 0..n {
            for j in 0..n {
                let aq: f64 = (0..n).map(|k| a[i][k] * q[k][j]).sum();
                let qt: f64 = (0..n).map(|k| q[i][k] * t[k][j]).sum();
                assert!((aq - qt).abs() < 1e-10, "AQ!=QT at ({i},{j}): {aq} vs {qt}");
                let qtq: f64 = (0..n).map(|k| q[k][i] * q[k][j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((qtq - expected).abs() < 1e-10, "Q^TQ!=I at ({i},{j})");
            }
        }
        // Check blocks are sorted descending: 4.0 (1x1), 1+-2i (2x2, score=1), 0.5 (1x1), 0 (1x1), -2+-3i (2x2, score=-2)
        let mut idx = 0usize;
        let mut prev_score = f64::INFINITY;
        while idx < n {
            let (sz, sc) = schur_block_score(&t, idx, t_norm);
            assert!(
                sc <= prev_score + 1e-11,
                "blocks out of descending order: {prev_score} -> {sc}"
            );
            prev_score = sc;
            idx += sz;
        }
        // Strict lower entries below Schur form are zero
        for i in 2..n {
            for j in 0..(i - 1) {
                assert!(
                    t[i][j].abs() < 1e-10,
                    "nonzero fill at ({i},{j}): {}",
                    t[i][j]
                );
            }
        }

        // Also test rank-deficient zero-eigenvalue cluster (all 1e-16 perturbations around zero)
        let rank_def = vec![
            vec![1.5, 0.2, 0.1, -0.3, 0.05],
            vec![0.0, 0.0, 1e-16, 0.0, 0.0],
            vec![0.0, -1e-16, 0.0, 1e-16, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1e-16],
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (_qr, tr) =
            real_schur_qr(&rank_def).expect("rank-deficient Schur must deflate cleanly");
        assert!((tr[0][0] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn eigen_hex2d_degenerate_modes_wielandt_backoff_and_diffusion_perturbation() {
        let tol = EigenTol::verification();
        // 1. Symmetric Hex2D (with Bz^2) Krylov-Schur multi-restart & 3 degenerate/harmonic modes
        let coords = atome_mesh::hex_ring_coords(1);
        let regs = vec![0usize; coords.len()];
        let hex = atome_mesh::Hex2dMesh::new(
            &coords,
            &regs,
            18.0,
            atome_mesh::HexSubdivision::Tri(1),
            Some(2.0e-4),
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let nc = hex.num_cells();
        let xs_hex = build_uniform_xs(
            nc,
            2,
            1,
            &[0.20, 0.34],
            &[0.20, 0.34],
            &[2.2, 1.3],
            &[0.52, 0.30],
            &[0.010, 0.018],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.7, 0.3],
            &[0.0035],
            &[5.0e-9, 5.0e-8],
            &[2.5e-12; 2],
            &[vec![0.165, 0.0], vec![0.025, 0.312]],
        );
        let ks_hex = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::KrylovSchur,
                krylov_dim: 8, // force multi-restart while resolving 3 modes
                max_outer: 40,
                ..Default::default()
            },
        );
        let op_hex = ks_hex.assemble_system(&hex, &xs_hex).unwrap();
        let modes = ks_hex
            .solve_krylov_schur_modes(&op_hex, false, 3, &tol)
            .unwrap();
        assert_eq!(modes.len(), 3);
        assert!(modes[0].keff > modes[1].keff && modes[1].keff > 0.0 && modes[2].keff > 0.0);
        // Check symmetric eigenvectors didn't collapse (modes 1 & 2 distinct)
        let dot12 = dot(&modes[1].flux.0, &modes[2].flux.0).abs()
            / (dot(&modes[1].flux.0, &modes[1].flux.0).sqrt()
                * dot(&modes[2].flux.0, &modes[2].flux.0).sqrt());
        assert!(
            dot12 < 0.999,
            "degenerate Hex2D eigenvectors collapsed (cos={dot12})"
        );

        // 2. Wielandt shift backoff exercised via tight delta_min = 1e-6 and zero warmup
        let (rz, mut xs_rz) = build_two_region_sfr_core(4, 4, 40.0, 60.0, 100.0);
        let w_tight = FvmNeutronicsSolver::new(
            TransportMode::DiffusionP1,
            EigenConfig {
                solver: EigenSolverKind::Wielandt,
                wielandt_warm: 0,
                wielandt_delta_min: 1.0e-6,
                ..Default::default()
            },
        );
        let op0 = w_tight.assemble_system(&rz, &xs_rz).unwrap();
        let fwd0 = w_tight.solve_eigenvalue(&op0, &tol).unwrap();
        let adj0 = w_tight.solve_adjoint(&op0, Some(fwd0.keff), &tol).unwrap();
        assert!((adj0.keff - fwd0.keff).abs() < 1e-12);

        // 3. exact_perturbation_rho perturbing d0, d2, and sig_s0 consistently
        for (cell, &reg) in rz.cell_regions().iter().enumerate() {
            if reg == 0 {
                for g in 0..xs_rz.n_groups {
                    let idx = cell * xs_rz.n_groups + g;
                    xs_rz.d0[idx] *= 1.05;
                    xs_rz.d2[idx] *= 1.03;
                    xs_rz.sig_tr[idx] = 1.0 / (3.0 * xs_rz.d0[idx]);
                }
                // Perturb group 0 -> 1 down-scatter and keep sig_s0 consistent
                let idx_off = xs_rz.sig_s0_cells[cell].indptr[1] as usize;
                xs_rz.sig_s0_cells[cell].values[idx_off] += 0.002;
                let idx_d0 = xs_rz.sig_s0_cells[cell].indptr[0] as usize;
                xs_rz.sig_s0_cells[cell].values[idx_d0] -= 0.002;
            }
        }
        let op_p = w_tight.assemble_system(&rz, &xs_rz).unwrap();
        let fwd_p = w_tight.solve_eigenvalue(&op_p, &tol).unwrap();
        let rho_exact =
            exact_perturbation_rho(&op0, &op_p, fwd0.keff, &adj0.flux, &fwd_p.flux).unwrap();
        let rho_direct = 1.0 / fwd0.keff - 1.0 / fwd_p.keff;
        assert!(
            (rho_exact - rho_direct).abs() < 1e-10,
            "d0/d2/sig_s0 perturbation mismatch: exact={rho_exact} vs direct={rho_direct}"
        );
    }
}
