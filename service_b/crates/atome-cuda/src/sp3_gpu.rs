//! GPU `SP3` `2x2` BSR solver using a single reusable group BSR buffer (`<= 6 GiB` VRAM),
//! narrowed `f32` block-Jacobi preconditioning, strict `f64` outer PCG/Wielandt iterations, and
//! full `117,493`-pin reconstruction.

use atome_data::{Bsr2x2MatrixF64, SolverErr};
#[cfg(feature = "cuda")]
use cudarc::driver::PushKernelArg as _;

/// Extracts range-checked FP32 `2x2` diagonal-block inverse preconditioner entries
/// `[inv00, inv01, inv10, inv11]` per cell from `bsr`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if any diagonal block is missing, singular, or overflows `f32`.
pub fn build_diag_inv_f32(bsr: &Bsr2x2MatrixF64) -> Result<Vec<f32>, SolverErr> {
    let nc = usize::try_from(bsr.n_cells)
        .map_err(|_| SolverErr::InvalidInput("Bsr2x2 n_cells overflow".to_owned()))?;
    let f32_lim = f64::from(f32::MAX);
    let mut out = Vec::with_capacity(nc * 4);
    for i in 0..nc {
        let b = bsr
            .diag_block(i)
            .ok_or_else(|| SolverErr::InvalidInput(format!("missing diag block {i}")))?;
        let det = b[0] * b[3] - b[1] * b[2];
        if !det.is_finite() || det.abs() < 1.0e-30 {
            return Err(SolverErr::InvalidInput(format!(
                "singular diag block at cell {i}"
            )));
        }
        for v in [b[3] / det, -b[1] / det, -b[2] / det, b[0] / det] {
            if !v.is_finite() || v.abs() > f32_lim {
                return Err(SolverErr::InvalidInput(format!(
                    "FP32 diag inverse overflow at cell {i}"
                )));
            }
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "explicitly finite and range-checked FP32 preconditioner entry"
            )]
            let narrow = v as f32;
            out.push(narrow);
        }
    }
    Ok(out)
}

/// Output from [`GpuSp3Solver::solve_multigroup_eigen_and_adjoint_gpu`] (`--features cuda`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEigenAndAdjointOut {
    /// Forward effective multiplication factor `k_eff`.
    pub keff_fwd: f64,
    /// Discrete transposed adjoint multiplication factor `k_eff^+`.
    pub keff_adj: f64,
    /// Forward multi-group flux vector `[g * dof_g + i]`.
    pub phi_fwd: Vec<f64>,
    /// Forward outer iterations executed.
    pub fwd_outer_iters: usize,
    /// Adjoint outer iterations executed.
    pub adj_outer_iters: usize,
    /// Total bytes moved across GPU kernels (for GDDR bandwidth accounting).
    pub bytes_moved: usize,
}

#[cfg(feature = "cuda")]
struct GpuGroupPcgWorkspace {
    x: cudarc::driver::CudaSlice<f64>,
    b: cudarc::driver::CudaSlice<f64>,
    r: cudarc::driver::CudaSlice<f64>,
    z: cudarc::driver::CudaSlice<f64>,
    p: cudarc::driver::CudaSlice<f64>,
    ap: cudarc::driver::CudaSlice<f64>,
    part: cudarc::driver::CudaSlice<f64>,
}

#[cfg(feature = "cuda")]
impl GpuGroupPcgWorkspace {
    fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ndof: usize,
    ) -> Result<Self, SolverErr> {
        let alloc = |len: usize, tag: &str| {
            stream
                .alloc_zeros::<f64>(len)
                .map_err(|e| SolverErr::InvalidInput(format!("pcg alloc {tag}: {e:?}")))
        };
        Ok(Self {
            x: alloc(ndof, "x")?,
            b: alloc(ndof, "b")?,
            r: alloc(ndof, "r")?,
            z: alloc(ndof, "z")?,
            p: alloc(ndof, "p")?,
            ap: alloc(ndof, "ap")?,
            part: alloc(256, "part")?,
        })
    }
}

/// Live `cudarc` `SP3` BSR & pin-reconstruction solver (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuSp3Solver<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

#[cfg(feature = "cuda")]
impl<'a> GpuSp3Solver<'a> {
    /// Creates a GPU `SP3` solver bound to `rt` and `lib`.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    fn deterministic_dot(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n: usize,
        d_a: &cudarc::driver::CudaSlice<f64>,
        d_b: &cudarc::driver::CudaSlice<f64>,
        d_part: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<f64, SolverErr> {
        let n_i32 =
            i32::try_from(n).map_err(|_| SolverErr::InvalidInput("dot len overflow".to_owned()))?;
        let grid_x = crate::kernels::checked_grid_1d(n, 256)?.clamp(1, 256);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "deterministic block-partial FP64 reduction into bounded partial array"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_vec_dot_partial_f64)
                    .arg(&n_i32)
                    .arg(d_a)
                    .arg(d_b),
                &mut *d_part,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("dot launch: {e:?}")))?;
        }
        let host = stream
            .clone_dtoh(d_part)
            .map_err(|e| SolverErr::InvalidInput(format!("dot dtoh: {e:?}")))?;
        let take = usize::try_from(grid_x)
            .unwrap_or(host.len())
            .min(host.len());
        Ok(host[..take].iter().sum())
    }

    fn launch_bsr_spmv(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        bsr_dev: (
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<f64>,
        ),
        d_x: &cudarc::driver::CudaSlice<f64>,
        d_y: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), SolverErr> {
        let (d_rp, d_ci, d_vals) = bsr_dev;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| SolverErr::InvalidInput("n_cells overflow".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(n_cells, 256)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "C29-checked grid launching disjoint row-wise 2x2 BSR SpMV"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_bsr2x2_spmv_f64)
                    .arg(&nc_i)
                    .arg(d_rp)
                    .arg(d_ci)
                    .arg(d_vals)
                    .arg(d_x),
                d_y,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv launch: {e:?}")))?;
        }
        Ok(())
    }

    fn launch_diag_precond(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        d_inv_f32: &cudarc::driver::CudaSlice<f32>,
        d_r: &cudarc::driver::CudaSlice<f64>,
        d_z: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), SolverErr> {
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| SolverErr::InvalidInput("n_cells overflow".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(n_cells, 256)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "C29-checked grid applying 2x2 FP32 diagonal preconditioner to disjoint cells"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_bsr2x2_diag_precond_f32_f64)
                    .arg(&nc_i)
                    .arg(d_inv_f32)
                    .arg(d_r),
                d_z,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("precond launch: {e:?}")))?;
        }
        Ok(())
    }

    fn launch_axpy(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n: usize,
        alpha: f64,
        d_x: &cudarc::driver::CudaSlice<f64>,
        d_y: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), SolverErr> {
        let n_i = i32::try_from(n).map_err(|_| SolverErr::InvalidInput("axpy len".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(n, 256)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "C29-checked 1D vector AXPY over disjoint elements"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_vec_axpy_f64)
                    .arg(&n_i)
                    .arg(&alpha)
                    .arg(d_x),
                d_y,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("axpy launch: {e:?}")))?;
        }
        Ok(())
    }

    fn launch_xpby(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n: usize,
        d_x: &cudarc::driver::CudaSlice<f64>,
        beta: f64,
        d_y: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), SolverErr> {
        let n_i = i32::try_from(n).map_err(|_| SolverErr::InvalidInput("xpby len".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(n, 256)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "C29-checked 1D vector XPBY over disjoint elements"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_vec_xpby_f64)
                    .arg(&n_i)
                    .arg(d_x)
                    .arg(&beta),
                d_y,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("xpby launch: {e:?}")))?;
        }
        Ok(())
    }

    /// Evaluates single-case `y = A x` (`FP64`) and `z = P^{-1} x` (`FP32` diagonal inverse)
    /// for CPU-oracle Suite 1 parity (`spmv_1g_33g_tri1`).
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on length mismatch or CUDA driver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Suite 1 SpMV oracle verification accepts i32 CSR/BSR arrays, FP32 preconditioner, and probe x"
    )]
    pub fn spmv_and_precond_f64(
        &self,
        n_cells: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        values_f64: &[f64],
        diag_inv_f32: &[f32],
        x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, usize), SolverErr> {
        let ndof = n_cells * 2;
        if row_ptr.len() != n_cells + 1
            || values_f64.len() != col_idx.len() * 4
            || diag_inv_f32.len() != n_cells * 4
            || x.len() != ndof
        {
            return Err(SolverErr::InvalidInput(
                "spmv_and_precond_f64 dimension mismatch".to_owned(),
            ));
        }
        let stream = self.rt.context().default_stream();
        let d_rp = stream
            .clone_htod(row_ptr)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(col_idx)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(values_f64)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv htod vals: {e:?}")))?;
        let d_inv = stream
            .clone_htod(diag_inv_f32)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv htod inv: {e:?}")))?;
        let d_x = stream
            .clone_htod(x)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv htod x: {e:?}")))?;
        let mut d_y = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv alloc y: {e:?}")))?;
        let mut d_z = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv alloc z: {e:?}")))?;

        self.launch_bsr_spmv(&stream, n_cells, (&d_rp, &d_ci, &d_vals), &d_x, &mut d_y)?;
        self.launch_diag_precond(&stream, n_cells, &d_inv, &d_x, &mut d_z)?;

        let y = stream
            .clone_dtoh(&d_y)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv dtoh y: {e:?}")))?;
        let z = stream
            .clone_dtoh(&d_z)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv dtoh z: {e:?}")))?;
        let bytes = (row_ptr.len() + col_idx.len()) * 4
            + (values_f64.len() + ndof * 3) * 8
            + diag_inv_f32.len() * 4;
        Ok((y, z, bytes))
    }

    /// Solves one within-group `SP3` system `A x = b` on GPU using reusable `i32` BSR buffers and
    /// `f32` diagonal preconditioning inside strict `f64` PCG (`< 6 GiB` single-group buffer).
    #[allow(
        clippy::too_many_arguments,
        reason = "reusable-buffer single-group GPU PCG linear solver"
    )]
    fn solve_within_group_pcg_f64_with_ws(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        bsr: &Bsr2x2MatrixF64,
        b_host: &[f64],
        x_host: &mut [f64],
        tol: f64,
        max_iters: usize,
        ws: &mut GpuGroupPcgWorkspace,
        bytes_moved: &mut usize,
    ) -> Result<usize, SolverErr> {
        let cu = bsr.to_cusparse_i32()?;
        let n_cells = atome_kernel::cast::u32_to_usize(bsr.n_cells);
        let ndof = n_cells * 2;
        if b_host.len() != ndof || x_host.len() != ndof {
            return Err(SolverErr::InvalidInput(
                "within-group GPU PCG buffer mismatch".to_owned(),
            ));
        }
        let inv_f32 = build_diag_inv_f32(bsr)?;
        let d_rp = stream
            .clone_htod(&cu.row_ptr)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&cu.col_idx)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(&cu.values)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod vals: {e:?}")))?;
        let d_inv = stream
            .clone_htod(&inv_f32)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod inv: {e:?}")))?;
        stream
            .memcpy_htod(x_host, &mut ws.x)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod x: {e:?}")))?;
        stream
            .memcpy_htod(b_host, &mut ws.b)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod b: {e:?}")))?;
        stream
            .memcpy_htod(b_host, &mut ws.r)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod r: {e:?}")))?;

        let b_norm = self
            .deterministic_dot(stream, ndof, &ws.b, &ws.b, &mut ws.part)?
            .sqrt();
        if b_norm == 0.0 {
            x_host.fill(0.0);
            return Ok(0);
        }

        // r = b - A x
        self.launch_bsr_spmv(stream, n_cells, (&d_rp, &d_ci, &d_vals), &ws.x, &mut ws.ap)?;
        self.launch_axpy(stream, ndof, -1.0, &ws.ap, &mut ws.r)?;
        self.launch_diag_precond(stream, n_cells, &d_inv, &ws.r, &mut ws.z)?;
        stream
            .memcpy_dtod(&ws.z, &mut ws.p)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg dtod p: {e:?}")))?;

        let mut rz = self.deterministic_dot(stream, ndof, &ws.r, &ws.z, &mut ws.part)?;
        let thresh = (tol * b_norm).max(1.0e-30);
        let mut iters = 0_usize;

        for it in 0..max_iters {
            let r_norm = self
                .deterministic_dot(stream, ndof, &ws.r, &ws.r, &mut ws.part)?
                .sqrt();
            if r_norm <= thresh {
                break;
            }
            iters = it + 1;
            self.launch_bsr_spmv(stream, n_cells, (&d_rp, &d_ci, &d_vals), &ws.p, &mut ws.ap)?;
            let pap = self.deterministic_dot(stream, ndof, &ws.p, &ws.ap, &mut ws.part)?;
            if !pap.is_finite() || pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            self.launch_axpy(stream, ndof, alpha, &ws.p, &mut ws.x)?;
            self.launch_axpy(stream, ndof, -alpha, &ws.ap, &mut ws.r)?;
            self.launch_diag_precond(stream, n_cells, &d_inv, &ws.r, &mut ws.z)?;
            let rz_new = self.deterministic_dot(stream, ndof, &ws.r, &ws.z, &mut ws.part)?;
            if !rz_new.is_finite() || rz == 0.0 {
                break;
            }
            let beta = rz_new / rz;
            self.launch_xpby(stream, ndof, &ws.z, beta, &mut ws.p)?;
            rz = rz_new;
        }
        let solved = stream
            .clone_dtoh(&ws.x)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg dtoh x: {e:?}")))?;
        x_host.copy_from_slice(&solved);
        *bytes_moved = bytes_moved.saturating_add(
            (cu.row_ptr.len() + cu.col_idx.len() + inv_f32.len()) * 4
                + (cu.values.len() + ndof * 6 * (iters + 1)) * 8,
        );
        Ok(iters)
    }

    fn run_gpu_eigen_loop(
        &self,
        op: &atome_neutronics::MultiGroupOperator,
        adjoint: bool,
        tol: &atome_data::EigenTol,
        init: Option<(&[f64], f64)>,
        bytes_moved: &mut usize,
    ) -> Result<(f64, Vec<f64>, usize), SolverErr> {
        let dof_g = op.dof_per_group();
        let total = op.total_dof();
        let ng = op.n_groups;
        let stream = self.rt.context().default_stream();
        let mut ws = GpuGroupPcgWorkspace::new(&stream, dof_g)?;
        let mut phi = match init {
            Some((v, _)) if v.len() == total => v.to_vec(),
            _ => vec![1.0_f64; total],
        };
        let norm0 = phi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        for v in &mut phi {
            *v /= norm0;
        }
        let mut keff = init.map_or(1.0_f64, |(_, k)| k);
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut out_iters = 0_usize;
        let mut converged = false;

        for outer in 0..1_500 {
            out_iters = outer + 1;
            let f_phi = if adjoint {
                op.apply_f_transpose(&phi)?
            } else {
                op.apply_f(&phi)?
            };
            let inv_k = 1.0 / keff;
            let mut phi_next = phi.clone();
            let inner_tol = (tol.inner_floor).max(1.0e-12).min(tol.flux_tol * 0.05);

            for step in 0..ng {
                let g = if adjoint { ng - 1 - step } else { step };
                let off = g * dof_g;
                for i in 0..dof_g {
                    group_rhs[i] = f_phi[off + i] * inv_k;
                }
                if adjoint {
                    op.apply_offdiag_scatter_group_transpose(&phi_next, g, &mut group_rhs)?;
                } else {
                    op.apply_offdiag_scatter_group(&phi_next, g, &mut group_rhs)?;
                }
                let bsr = if adjoint {
                    op.within_group_sp3_bsr_transpose(g)?
                } else {
                    op.within_group_sp3_bsr(g)
                }
                .ok_or_else(|| {
                    SolverErr::InvalidInput(format!("group {g} missing SP3 BSR matrix"))
                })?;
                let _ = self.solve_within_group_pcg_f64_with_ws(
                    &stream,
                    bsr,
                    &group_rhs,
                    &mut phi_next[off..off + dof_g],
                    inner_tol,
                    2_000,
                    &mut ws,
                    bytes_moved,
                )?;
            }

            let f_next = if adjoint {
                op.apply_f_transpose(&phi_next)?
            } else {
                op.apply_f(&phi_next)?
            };
            let num: f64 = f_next.iter().zip(&f_next).map(|(a, b)| a * b).sum();
            let den: f64 = f_next.iter().zip(&f_phi).map(|(a, b)| a * b).sum();
            let k_new = keff * (num / den);
            let next_norm = phi_next
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1.0e-30);
            for v in &mut phi_next {
                *v /= next_norm;
            }
            let dk = (k_new - keff).abs();
            let df = phi_next
                .iter()
                .zip(&phi)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            keff = k_new;
            phi = phi_next;
            if dk <= tol.k_tol && df <= tol.flux_tol {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(SolverErr::NonConverged(format!(
                "GPU power iteration (adjoint={adjoint}) did not converge within 1500 outer sweeps"
            )));
        }
        Ok((keff, phi, out_iters))
    }

    /// Runs GPU group-by-group `SP3` forward + discrete adjoint criticality solve on
    /// [`atome_neutronics::MultiGroupOperator`] using reusable BSR + `f32` preconditioning.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if any group matrix is non-`SP3` or GPU launches fail.
    pub fn solve_multigroup_eigen_and_adjoint_gpu(
        &self,
        op: &atome_neutronics::MultiGroupOperator,
        tol: &atome_data::EigenTol,
        init_fwd: Option<(&[f64], f64)>,
    ) -> Result<GpuEigenAndAdjointOut, SolverErr> {
        let mut bytes_moved = 0_usize;
        let (keff_fwd, phi_fwd, fwd_outer_iters) =
            self.run_gpu_eigen_loop(op, false, tol, init_fwd, &mut bytes_moved)?;
        let (keff_adj, _, adj_outer_iters) =
            self.run_gpu_eigen_loop(op, true, tol, Some((&phi_fwd, keff_fwd)), &mut bytes_moved)?;
        Ok(GpuEigenAndAdjointOut {
            keff_fwd,
            keff_adj,
            phi_fwd,
            fwd_outer_iters,
            adj_outer_iters,
            bytes_moved,
        })
    }

    /// Reconstructs all individual fuel/blanket pin powers across `919` assemblies on GPU
    /// (`sp3_reconstruct_pins_f64`), matching CPU [`atome_data::reconstruct_core_pin_powers`].
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on length mismatches, `i32` overflow, or launch errors.
    pub fn reconstruct_pins_gpu(
        &self,
        sa_pin_offsets: &[u32],
        sa_powers_w: &[f64],
        pin_form_factors: &[f64],
    ) -> Result<(Vec<f64>, usize), SolverErr> {
        let n_sa = sa_powers_w.len();
        let n_pins = pin_form_factors.len();
        if sa_pin_offsets.len() != n_sa + 1 {
            return Err(SolverErr::InvalidInput(
                "reconstruct_pins_gpu sa_pin_offsets len mismatch".to_owned(),
            ));
        }
        let offsets_i32: Vec<i32> = sa_pin_offsets
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| SolverErr::InvalidInput("sa_pin_offsets exceeds i32::MAX".to_owned()))?;

        let stream = self.rt.context().default_stream();
        let d_off = stream
            .clone_htod(&offsets_i32)
            .map_err(|e| SolverErr::InvalidInput(format!("recon htod off: {e:?}")))?;
        let d_sa = stream
            .clone_htod(sa_powers_w)
            .map_err(|e| SolverErr::InvalidInput(format!("recon htod sa: {e:?}")))?;
        let d_ff = stream
            .clone_htod(pin_form_factors)
            .map_err(|e| SolverErr::InvalidInput(format!("recon htod ff: {e:?}")))?;
        let mut d_pins = stream
            .alloc_zeros::<f64>(n_pins)
            .map_err(|e| SolverErr::InvalidInput(format!("recon alloc pins: {e:?}")))?;

        let n_sa_i =
            i32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("n_sa overflow".to_owned()))?;
        let grid_x =
            u32::try_from(n_sa).map_err(|_| SolverErr::InvalidInput("grid n_sa".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "1 block per SA reconstructing disjoint per-assembly pin power slices"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_reconstruct_pins_f64)
                    .arg(&n_sa_i)
                    .arg(&d_off)
                    .arg(&d_sa)
                    .arg(&d_ff),
                &mut d_pins,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("recon launch: {e:?}")))?;
        }
        let pins = stream
            .clone_dtoh(&d_pins)
            .map_err(|e| SolverErr::InvalidInput(format!("recon dtoh pins: {e:?}")))?;
        let bytes = offsets_i32.len() * 4 + (sa_powers_w.len() + n_pins * 2) * 8;
        Ok((pins, bytes))
    }
}
