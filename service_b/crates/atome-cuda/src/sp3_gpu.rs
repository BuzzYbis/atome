//! GPU `SP3` `2x2` BSR solver using cached device-resident `i32` BSR buffers (`<= 6 GiB` VRAM),
//! fused grid-stride PCG kernels with narrowed `f32` block-Jacobi preconditioning, GPU-accelerated
//! `1G`/`2G` `odCMFD` via [`GpuCmfdSweeper`], strict `f64` outer Krylov/CMFD, and full
//! `117,493`-pin reconstruction.

use atome_data::{Bsr2x2MatrixF64, EigenTol, FluxVec, MacroXsField, SolverErr};
#[cfg(feature = "cuda")]
use atome_mesh::GeometryEngine;
#[cfg(feature = "cuda")]
use atome_neutronics::{
    CmfdConfig, CmfdEigenSolution, CpuFineGroupSweeper, EigenConfig, FineGroupSweeper,
    solve_adjoint_cmfd_with_sweeper, solve_eigenvalue_cmfd_with_sweeper,
};
use atome_neutronics::{MultiGroupOperator, TransportMode};
#[cfg(feature = "cuda")]
use cudarc::driver::PushKernelArg as _;

/// Constructs a unit-scalar-flux seed vector with positive physical scalar flux (`phi_0 = 1.0`,
/// `phi_2 = 0.0` in `SP3` mode where `phi_0 = vec[2*i] - 2*vec[2*i+1]`).
#[must_use]
pub fn uniform_positive_flux_seed(mode: TransportMode, total_dof: usize) -> Vec<f64> {
    let mut phi = vec![0.0_f64; total_dof];
    match mode {
        TransportMode::TransportSp3 => {
            for idx in (0..total_dof).step_by(2) {
                phi[idx] = 1.0;
            }
        }
        TransportMode::DiffusionP1 => phi.fill(1.0),
    }
    phi
}

/// Canonicalizes eigenvector orientation by flipping `phi -> -phi` if the dominant-magnitude
/// physical scalar flux (`op.scalar_flux_at`) is negative.
pub fn canonicalize_flux_sign(op: &MultiGroupOperator, phi: &mut [f64]) {
    if phi.len() != op.total_dof() {
        return;
    }
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..op.n_groups {
        for c in 0..op.n_cells {
            let s = op.scalar_flux_at(phi, g, c);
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
    }
}

/// Cache all group BSR matrices simultaneously on device up to `1.5 GiB`, then stream one
/// group at a time into a single reusable buffer so multi-group 33G VRAM stays well under `6 GiB`.
#[cfg(feature = "cuda")]
const MAX_RESIDENT_BSR_BYTES: usize = 1_536 * 1024 * 1024;
#[cfg(feature = "cuda")]
const PCG_REDUCE_MAX_BLOCKS: usize = 512;
#[cfg(feature = "cuda")]
const PCG_BATCH_ITERS: usize = 8;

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
    /// Discrete adjoint multi-group flux vector `[g * dof_g + i]`.
    pub phi_adj: Vec<f64>,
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
    r: cudarc::driver::CudaSlice<f64>,
    z: cudarc::driver::CudaSlice<f64>,
    p: cudarc::driver::CudaSlice<f64>,
    ap: cudarc::driver::CudaSlice<f64>,
    part: cudarc::driver::CudaSlice<f64>,
    d_scalars: cudarc::driver::CudaSlice<f64>,
    host_scalars: [f64; 8],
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
        let part_len = PCG_REDUCE_MAX_BLOCKS * 2;
        Ok(Self {
            x: alloc(ndof, "x")?,
            r: alloc(ndof, "r")?,
            z: alloc(ndof, "z")?,
            p: alloc(ndof, "p")?,
            ap: alloc(ndof, "ap")?,
            part: alloc(part_len, "part")?,
            d_scalars: alloc(8, "scalars")?,
            host_scalars: [0.0_f64; 8],
        })
    }
}

#[cfg(feature = "cuda")]
struct DevGroupBsrRef<'s> {
    rp: &'s cudarc::driver::CudaSlice<i32>,
    ci: &'s cudarc::driver::CudaSlice<i32>,
    vals: &'s cudarc::driver::CudaSlice<f64>,
    inv_f32: &'s cudarc::driver::CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
enum CachedBsrStorage {
    AllGroupsResident {
        d_vals: Vec<cudarc::driver::CudaSlice<f64>>,
        d_inv_f32: Vec<cudarc::driver::CudaSlice<f32>>,
    },
    StreamingSingleGroup {
        d_vals: cudarc::driver::CudaSlice<f64>,
        d_inv_f32: cudarc::driver::CudaSlice<f32>,
        host_vals: Vec<Vec<f64>>,
        host_inv: Vec<Vec<f32>>,
    },
}

#[cfg(feature = "cuda")]
struct CachedBsrOperator {
    n_cells: usize,
    nnz_blocks: usize,
    d_rp: cudarc::driver::CudaSlice<i32>,
    d_ci: cudarc::driver::CudaSlice<i32>,
    storage: CachedBsrStorage,
    upload_bytes: usize,
}

#[cfg(feature = "cuda")]
impl CachedBsrOperator {
    fn from_single_bsr(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        bsr: &Bsr2x2MatrixF64,
    ) -> Result<Self, SolverErr> {
        let cu = bsr.to_cusparse_i32()?;
        let n_cells = atome_kernel::cast::u32_to_usize(bsr.n_cells);
        let nnz_blocks = cu.col_idx.len();
        let inv = build_diag_inv_f32(bsr)?;
        let d_rp = stream
            .clone_htod(&cu.row_ptr)
            .map_err(|e| SolverErr::InvalidInput(format!("bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&cu.col_idx)
            .map_err(|e| SolverErr::InvalidInput(format!("bsr htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(&cu.values)
            .map_err(|e| SolverErr::InvalidInput(format!("bsr htod vals: {e:?}")))?;
        let d_inv = stream
            .clone_htod(&inv)
            .map_err(|e| SolverErr::InvalidInput(format!("bsr htod inv: {e:?}")))?;
        let upload_bytes = (cu.row_ptr.len() + nnz_blocks + inv.len()) * 4 + cu.values.len() * 8;
        Ok(Self {
            n_cells,
            nnz_blocks,
            d_rp,
            d_ci,
            storage: CachedBsrStorage::AllGroupsResident {
                d_vals: vec![d_vals],
                d_inv_f32: vec![d_inv],
            },
            upload_bytes,
        })
    }

    fn from_multigroup(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Self, SolverErr> {
        let ng = op.n_groups;
        let mut group_cus = Vec::with_capacity(ng);
        let mut group_invs = Vec::with_capacity(ng);
        for g in 0..ng {
            let bsr = if adjoint {
                op.within_group_sp3_bsr_transpose(g)?
            } else {
                op.within_group_sp3_bsr(g)
            }
            .ok_or_else(|| SolverErr::InvalidInput(format!("group {g} missing SP3 BSR matrix")))?;
            group_cus.push(bsr.to_cusparse_i32()?);
            group_invs.push(build_diag_inv_f32(bsr)?);
        }
        let n_cells = op.n_cells;
        let nnz_blocks = group_cus[0].col_idx.len();
        for (g, cu) in group_cus.iter().enumerate() {
            if cu.row_ptr.len() != n_cells + 1 || cu.col_idx.len() != nnz_blocks {
                return Err(SolverErr::InvalidInput(format!(
                    "group {g} BSR pattern differs from group 0"
                )));
            }
        }
        let d_rp = stream
            .clone_htod(&group_cus[0].row_ptr)
            .map_err(|e| SolverErr::InvalidInput(format!("mg bsr htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(&group_cus[0].col_idx)
            .map_err(|e| SolverErr::InvalidInput(format!("mg bsr htod ci: {e:?}")))?;
        let per_group_bytes = nnz_blocks * 4 * 8 + n_cells * 4 * 4;
        let resident_all = ng.saturating_mul(per_group_bytes) <= MAX_RESIDENT_BSR_BYTES;
        let mut upload_bytes = (n_cells + 1 + nnz_blocks) * 4;
        let storage = if resident_all {
            let mut d_vals = Vec::with_capacity(ng);
            let mut d_inv_f32 = Vec::with_capacity(ng);
            for (cu, inv) in group_cus.iter().zip(&group_invs) {
                d_vals.push(
                    stream
                        .clone_htod(&cu.values)
                        .map_err(|e| SolverErr::InvalidInput(format!("mg bsr vals: {e:?}")))?,
                );
                d_inv_f32.push(
                    stream
                        .clone_htod(inv)
                        .map_err(|e| SolverErr::InvalidInput(format!("mg bsr inv: {e:?}")))?,
                );
                upload_bytes = upload_bytes.saturating_add(per_group_bytes);
            }
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv_f32 }
        } else {
            let d_vals = stream
                .clone_htod(&group_cus[0].values)
                .map_err(|e| SolverErr::InvalidInput(format!("stream bsr vals: {e:?}")))?;
            let d_inv_f32 = stream
                .clone_htod(&group_invs[0])
                .map_err(|e| SolverErr::InvalidInput(format!("stream bsr inv: {e:?}")))?;
            upload_bytes = upload_bytes.saturating_add(per_group_bytes);
            let host_vals = group_cus.into_iter().map(|cu| cu.values).collect();
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv_f32,
                host_vals,
                host_inv: group_invs,
            }
        };
        Ok(Self {
            n_cells,
            nnz_blocks,
            d_rp,
            d_ci,
            storage,
            upload_bytes,
        })
    }

    fn prepare_group<'s>(
        &'s mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        g: usize,
        bytes_moved: &mut usize,
    ) -> Result<DevGroupBsrRef<'s>, SolverErr> {
        match &mut self.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, d_inv_f32 } => Ok(DevGroupBsrRef {
                rp: &self.d_rp,
                ci: &self.d_ci,
                vals: &d_vals[g],
                inv_f32: &d_inv_f32[g],
            }),
            CachedBsrStorage::StreamingSingleGroup {
                d_vals,
                d_inv_f32,
                host_vals,
                host_inv,
            } => {
                stream
                    .memcpy_htod(&host_vals[g], d_vals)
                    .map_err(|e| SolverErr::InvalidInput(format!("stream vals {g}: {e:?}")))?;
                stream
                    .memcpy_htod(&host_inv[g], d_inv_f32)
                    .map_err(|e| SolverErr::InvalidInput(format!("stream inv {g}: {e:?}")))?;
                *bytes_moved =
                    bytes_moved.saturating_add(host_vals[g].len() * 8 + host_inv[g].len() * 4);
                Ok(DevGroupBsrRef {
                    rp: &self.d_rp,
                    ci: &self.d_ci,
                    vals: d_vals,
                    inv_f32: d_inv_f32,
                })
            }
        }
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

    fn launch_precond_and_dots_async(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        d_inv_f32: &cudarc::driver::CudaSlice<f32>,
        d_r: &cudarc::driver::CudaSlice<f64>,
        d_z: &mut cudarc::driver::CudaSlice<f64>,
        d_part: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<u32, SolverErr> {
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| SolverErr::InvalidInput("precond_dots n_cells".to_owned()))?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_x = crate::kernels::checked_grid_1d(n_cells, 256)?.clamp(1, max_g);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "C29-checked fused FP32 preconditioner and dual deterministic reductions"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                cudarc::driver::PushKernelArg::arg(
                    stream
                        .launch_builder(&self.lib.sp3_precond_and_dots_f32_f64)
                        .arg(&nc_i)
                        .arg(d_inv_f32)
                        .arg(d_r),
                    &mut *d_z,
                ),
                &mut *d_part,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("precond_dots launch: {e:?}")))?;
        }
        Ok(grid_x)
    }

    fn launch_pcg_init_scalars(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_blocks: u32,
        thresh_sq: f64,
        d_part: &cudarc::driver::CudaSlice<f64>,
        d_scalars: &mut cudarc::driver::CudaSlice<f64>,
    ) -> Result<(), SolverErr> {
        let nb_i = i32::try_from(n_blocks)
            .map_err(|_| SolverErr::InvalidInput("pcg_init n_blocks".to_owned()))?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        #[allow(
            unsafe_code,
            reason = "single-block deterministic shared reduction initializing device PCG scalars"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_pcg_init_scalars_f64)
                    .arg(&nb_i)
                    .arg(&thresh_sq)
                    .arg(d_part),
                d_scalars,
            )
            .launch(cfg)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg_init launch: {e:?}")))?;
        }
        Ok(())
    }

    fn launch_pcg_batch_step(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: f64,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), SolverErr> {
        let ndof = n_cells * 2;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| SolverErr::InvalidInput("pcg step n_cells".to_owned()))?;
        let ndof_i =
            i32::try_from(ndof).map_err(|_| SolverErr::InvalidInput("pcg step ndof".to_owned()))?;
        let nb_i = i32::try_from(grid_red)
            .map_err(|_| SolverErr::InvalidInput("pcg step n_blocks".to_owned()))?;
        let cfg_red = cudarc::driver::LaunchConfig {
            grid_dim: (grid_red, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_one = cudarc::driver::LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_vec = cudarc::driver::LaunchConfig {
            grid_dim: (crate::kernels::checked_grid_1d(ndof, 256)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        #[allow(
            unsafe_code,
            reason = "device-resident fused PCG step with shared-tree reductions and zero host sync"
        )]
        unsafe {
            cudarc::driver::PushKernelArg::arg(
                cudarc::driver::PushKernelArg::arg(
                    stream
                        .launch_builder(&self.lib.sp3_bsr2x2_spmv_and_dot_dev_f64)
                        .arg(&nc_i)
                        .arg(bsr_dev.rp)
                        .arg(bsr_dev.ci)
                        .arg(bsr_dev.vals)
                        .arg(&ws.p)
                        .arg(&ws.d_scalars),
                    &mut ws.ap,
                ),
                &mut ws.part,
            )
            .launch(cfg_red)
            .map_err(|e| SolverErr::InvalidInput(format!("spmv_dot_dev launch: {e:?}")))?;

            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_pcg_finalize_alpha_f64)
                    .arg(&nb_i)
                    .arg(&ws.part),
                &mut ws.d_scalars,
            )
            .launch(cfg_one)
            .map_err(|e| SolverErr::InvalidInput(format!("finalize_alpha launch: {e:?}")))?;

            cudarc::driver::PushKernelArg::arg(
                cudarc::driver::PushKernelArg::arg(
                    cudarc::driver::PushKernelArg::arg(
                        cudarc::driver::PushKernelArg::arg(
                            stream
                                .launch_builder(&self.lib.sp3_pcg_xr_precond_dots_dev_f32_f64)
                                .arg(&nc_i)
                                .arg(bsr_dev.inv_f32)
                                .arg(&ws.p)
                                .arg(&ws.ap)
                                .arg(&ws.d_scalars),
                            &mut ws.x,
                        ),
                        &mut ws.r,
                    ),
                    &mut ws.z,
                ),
                &mut ws.part,
            )
            .launch(cfg_red)
            .map_err(|e| SolverErr::InvalidInput(format!("xr_precond_dots_dev launch: {e:?}")))?;

            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_pcg_finalize_beta_f64)
                    .arg(&nb_i)
                    .arg(&thresh_sq)
                    .arg(&ws.part),
                &mut ws.d_scalars,
            )
            .launch(cfg_one)
            .map_err(|e| SolverErr::InvalidInput(format!("finalize_beta launch: {e:?}")))?;

            cudarc::driver::PushKernelArg::arg(
                stream
                    .launch_builder(&self.lib.sp3_pcg_update_p_dev_f64)
                    .arg(&ndof_i)
                    .arg(&ws.d_scalars)
                    .arg(&ws.z),
                &mut ws.p,
            )
            .launch(cfg_vec)
            .map_err(|e| SolverErr::InvalidInput(format!("update_p_dev launch: {e:?}")))?;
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

    #[allow(
        clippy::too_many_arguments,
        reason = "cached-BSR fused-kernel within-group GPU PCG linear solver"
    )]
    fn solve_within_group_cached_pcg_f64(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        cached: &mut CachedBsrOperator,
        group: usize,
        b_host: &[f64],
        x_host: &mut [f64],
        tol: f64,
        max_iters: usize,
        ws: &mut GpuGroupPcgWorkspace,
        bytes_moved: &mut usize,
    ) -> Result<usize, SolverErr> {
        let n_cells = cached.n_cells;
        let ndof = n_cells * 2;
        if b_host.len() != ndof || x_host.len() != ndof {
            return Err(SolverErr::InvalidInput(
                "within-group GPU PCG buffer mismatch".to_owned(),
            ));
        }
        let b_norm = b_host.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            x_host.fill(0.0);
            return Ok(0);
        }
        let nnz_blocks = cached.nnz_blocks;
        let bsr_dev = cached.prepare_group(stream, group, bytes_moved)?;
        let x_is_zero = x_host.iter().all(|&v| v == 0.0);
        stream
            .memcpy_htod(b_host, &mut ws.r)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg htod r: {e:?}")))?;
        if x_is_zero {
            stream
                .memset_zeros(&mut ws.x)
                .map_err(|e| SolverErr::InvalidInput(format!("pcg zero x: {e:?}")))?;
        } else {
            stream
                .memcpy_htod(x_host, &mut ws.x)
                .map_err(|e| SolverErr::InvalidInput(format!("pcg htod x: {e:?}")))?;
            self.launch_bsr_spmv(
                stream,
                n_cells,
                (bsr_dev.rp, bsr_dev.ci, bsr_dev.vals),
                &ws.x,
                &mut ws.ap,
            )?;
            self.launch_axpy(stream, ndof, -1.0, &ws.ap, &mut ws.r)?;
        }

        let grid_red = self.launch_precond_and_dots_async(
            stream,
            n_cells,
            bsr_dev.inv_f32,
            &ws.r,
            &mut ws.z,
            &mut ws.part,
        )?;
        let thresh = (tol * b_norm).max(1.0e-30);
        let thresh_sq = thresh * thresh;
        self.launch_pcg_init_scalars(stream, grid_red, thresh_sq, &ws.part, &mut ws.d_scalars)?;
        stream
            .memcpy_dtod(&ws.z, &mut ws.p)
            .map_err(|e| SolverErr::InvalidInput(format!("pcg dtod p: {e:?}")))?;

        let mut batch_start = 0_usize;
        let mut active_iters = 0_usize;
        while batch_start < max_iters {
            let batch_len = (max_iters - batch_start).min(PCG_BATCH_ITERS);
            for _ in 0..batch_len {
                self.launch_pcg_batch_step(stream, n_cells, grid_red, thresh_sq, &bsr_dev, ws)?;
            }
            stream
                .memcpy_dtoh(&ws.d_scalars, &mut ws.host_scalars)
                .map_err(|e| SolverErr::InvalidInput(format!("pcg dtoh scalars: {e:?}")))?;
            let max_it_f = atome_kernel::cast::usize_to_f64(max_iters);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "device iteration counter explicitly clamped into 0..=max_iters"
            )]
            {
                active_iters = ws.host_scalars[6].clamp(0.0, max_it_f).round() as usize;
            }
            if ws.host_scalars[7] != 0.0 {
                break;
            }
            batch_start += batch_len;
        }

        if active_iters > 0 {
            stream
                .memcpy_dtoh(&ws.x, x_host)
                .map_err(|e| SolverErr::InvalidInput(format!("pcg dtoh x: {e:?}")))?;
        }
        let iter_bytes = nnz_blocks * 36 + (n_cells + 1) * 4 + n_cells * 16 + ndof * 88;
        let init_vec_bytes = if x_is_zero {
            ndof * 32
        } else {
            ndof * 48 + nnz_blocks * 36
        };
        *bytes_moved = bytes_moved
            .saturating_add(init_vec_bytes)
            .saturating_add(active_iters.saturating_mul(iter_bytes));
        Ok(active_iters)
    }

    /// Solves a single-group fixed-source `SP3` `2x2` BSR system `A x = rhs` on GPU.
    /// Returns `(sol, pcg_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] on length mismatch or CUDA driver failure.
    pub fn solve_fixed_source_bsr_gpu(
        &self,
        bsr: &Bsr2x2MatrixF64,
        rhs: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, usize), SolverErr> {
        let stream = self.rt.context().default_stream();
        let mut cached = CachedBsrOperator::from_single_bsr(&stream, bsr)?;
        let ndof = cached.n_cells * 2;
        if rhs.len() != ndof {
            return Err(SolverErr::InvalidInput(
                "fixed-source GPU SP3 RHS length mismatch".to_owned(),
            ));
        }
        let mut ws = GpuGroupPcgWorkspace::new(&stream, ndof)?;
        let mut x = vec![0.0_f64; ndof];
        let mut bytes_moved = cached.upload_bytes;
        let iters = self.solve_within_group_cached_pcg_f64(
            &stream,
            &mut cached,
            0,
            rhs,
            &mut x,
            tol,
            max_iters,
            &mut ws,
            &mut bytes_moved,
        )?;
        Ok((x, iters, bytes_moved))
    }

    /// Solves forward (`adjoint == false`) or discrete adjoint (`adjoint == true`) power iteration
    /// on GPU using cached BSR device buffers and fused PCG kernels.
    /// Returns `(k_eff, phi, outer_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if any group matrix is non-`SP3`, GPU launches fail, or outer loop does not converge.
    pub fn solve_single_eigen_gpu(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        tol: &EigenTol,
        init: Option<(&[f64], f64)>,
    ) -> Result<(f64, Vec<f64>, usize, usize), SolverErr> {
        let dof_g = op.dof_per_group();
        let total = op.total_dof();
        let ng = op.n_groups;
        let stream = self.rt.context().default_stream();
        let mut cached = CachedBsrOperator::from_multigroup(&stream, op, adjoint)?;
        let mut ws = GpuGroupPcgWorkspace::new(&stream, dof_g)?;
        let mut bytes_moved = cached.upload_bytes;

        let mut phi = match init {
            Some((v, _)) if v.len() == total => v.to_vec(),
            _ => uniform_positive_flux_seed(op.mode, total),
        };
        canonicalize_flux_sign(op, &mut phi);
        let norm0 = phi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-30);
        for v in &mut phi {
            *v /= norm0;
        }
        let mut keff = init.map_or(1.0_f64, |(_, k)| k);
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut phi0_cell = vec![0.0_f64; op.n_cells * ng];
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
            op.init_phi0_cell_cache(&phi_next, &mut phi0_cell)?;
            let floor = tol.inner_floor.max(1.0e-14);
            let inner_tol = (tol.flux_tol * 0.05).max(floor).min(1.0e-9_f64.max(floor));

            for step in 0..ng {
                let g = if adjoint { ng - 1 - step } else { step };
                let off = g * dof_g;
                for i in 0..dof_g {
                    group_rhs[i] = f_phi[off + i] * inv_k;
                }
                op.accumulate_offdiag_scatter_cached(adjoint, g, &phi0_cell, &mut group_rhs)?;
                let _ = self.solve_within_group_cached_pcg_f64(
                    &stream,
                    &mut cached,
                    g,
                    &group_rhs,
                    &mut phi_next[off..off + dof_g],
                    inner_tol,
                    2_000,
                    &mut ws,
                    &mut bytes_moved,
                )?;
                op.update_phi0_cell_cache_group(&phi_next[off..off + dof_g], g, &mut phi0_cell)?;
            }

            let f_next = if adjoint {
                op.apply_f_transpose(&phi_next)?
            } else {
                op.apply_f(&phi_next)?
            };
            let num: f64 = f_next.iter().zip(&f_next).map(|(a, b)| a * b).sum();
            let den: f64 = f_next.iter().zip(&f_phi).map(|(a, b)| a * b).sum();
            let k_new = keff * (num / den);
            if !den.is_finite() || den.abs() <= 1.0e-30 || !k_new.is_finite() || k_new <= 0.0 {
                return Err(SolverErr::NonConverged(format!(
                    "GPU power iteration (adjoint={adjoint}) Rayleigh quotient collapsed (den={den:.3e}, k_new={k_new:.3e})"
                )));
            }
            canonicalize_flux_sign(op, &mut phi_next);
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
        canonicalize_flux_sign(op, &mut phi);
        Ok((keff, phi, out_iters, bytes_moved))
    }

    /// Runs GPU group-by-group `SP3` forward + discrete adjoint criticality solve on
    /// [`MultiGroupOperator`] using cached BSR + `f32` preconditioning.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if any group matrix is non-`SP3` or GPU launches fail.
    pub fn solve_multigroup_eigen_and_adjoint_gpu(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        init_fwd: Option<(&[f64], f64)>,
    ) -> Result<GpuEigenAndAdjointOut, SolverErr> {
        let (keff_fwd, phi_fwd, fwd_outer_iters, b_fwd) =
            self.solve_single_eigen_gpu(op, false, tol, init_fwd)?;
        let (keff_adj, phi_adj, adj_outer_iters, b_adj) =
            self.solve_single_eigen_gpu(op, true, tol, Some((&phi_fwd, keff_fwd)))?;
        Ok(GpuEigenAndAdjointOut {
            keff_fwd,
            keff_adj,
            phi_fwd,
            phi_adj,
            fwd_outer_iters,
            adj_outer_iters,
            bytes_moved: b_fwd.saturating_add(b_adj),
        })
    }

    /// Solves the multi-group `SP3` forward eigenvalue problem with CPU `1G`/`2G` `odCMFD`
    /// coarse acceleration and GPU cached-BSR fused-PCG fine-group transport sweeps.
    /// Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_eigenvalue_cmfd with GPU telemetry byte count"
    )]
    pub fn solve_eigen_cmfd_gpu(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(CmfdEigenSolution, usize), SolverErr> {
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = solve_eigenvalue_cmfd_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, op, false)?;
        let sol = solve_eigenvalue_cmfd_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            guess,
            &mut sweeper,
        )?;
        Ok((sol, sweeper.bytes_moved()))
    }

    /// Solves the discrete algebraic adjoint with `odCMFD` coarse acceleration and GPU
    /// cached-BSR fused-PCG fine-group transport sweeps. Returns `(CmfdEigenSolution, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if CMFD or CUDA sweep fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors solve_adjoint_cmfd with GPU telemetry byte count"
    )]
    pub fn solve_adjoint_cmfd_gpu(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        op: &MultiGroupOperator,
        eigen_cfg: &EigenConfig,
        cmfd_cfg: &CmfdConfig,
        tol: &EigenTol,
        keff_fwd: Option<f64>,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(CmfdEigenSolution, usize), SolverErr> {
        if op.mode == TransportMode::DiffusionP1 {
            let mut cpu = CpuFineGroupSweeper::new();
            let sol = solve_adjoint_cmfd_with_sweeper(
                mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, &mut cpu,
            )?;
            return Ok((sol, 0));
        }
        let mut sweeper = GpuCmfdSweeper::new(self.rt, self.lib, op, true)?;
        let sol = solve_adjoint_cmfd_with_sweeper(
            mesh,
            xs,
            op,
            eigen_cfg,
            cmfd_cfg,
            tol,
            keff_fwd,
            guess,
            &mut sweeper,
        )?;
        Ok((sol, sweeper.bytes_moved()))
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

/// Device-resident GPU [`FineGroupSweeper`] driving `1G`/`2G` `odCMFD` without per-sweep
/// BSR reallocations (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuCmfdSweeper<'a> {
    sp3: GpuSp3Solver<'a>,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    cached: CachedBsrOperator,
    adjoint: bool,
    n_groups: usize,
    ws: GpuGroupPcgWorkspace,
    group_rhs: Vec<f64>,
    phi0_cell: Vec<f64>,
    bytes_moved: usize,
}

#[cfg(feature = "cuda")]
impl<'a> GpuCmfdSweeper<'a> {
    /// Allocates device BSR storage (cached across all CMFD cycles) and PCG workspace for `op`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if any group matrix is non-`SP3` or CUDA allocations fail.
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
        op: &MultiGroupOperator,
        adjoint: bool,
    ) -> Result<Self, SolverErr> {
        let stream = rt.context().default_stream();
        let cached = CachedBsrOperator::from_multigroup(&stream, op, adjoint)?;
        let ws = GpuGroupPcgWorkspace::new(&stream, op.dof_per_group())?;
        let upload_bytes = cached.upload_bytes;
        Ok(Self {
            sp3: GpuSp3Solver::new(rt, lib),
            stream,
            cached,
            adjoint,
            n_groups: op.n_groups,
            ws,
            group_rhs: vec![0.0_f64; op.dof_per_group()],
            phi0_cell: vec![0.0_f64; op.n_cells * op.n_groups],
            bytes_moved: upload_bytes,
        })
    }

    /// Cumulative device bytes moved across matrix uploads and PCG sweeps.
    #[must_use]
    pub fn bytes_moved(&self) -> usize {
        self.bytes_moved
    }
}

#[cfg(feature = "cuda")]
impl FineGroupSweeper for GpuCmfdSweeper<'_> {
    fn sweep_into(
        &mut self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        x_out: &mut [f64],
    ) -> Result<(), SolverErr> {
        if adjoint != self.adjoint
            || op.n_cells != self.cached.n_cells
            || op.n_groups != self.n_groups
        {
            self.cached = CachedBsrOperator::from_multigroup(&self.stream, op, adjoint)?;
            self.adjoint = adjoint;
            self.n_groups = op.n_groups;
            self.bytes_moved = self.bytes_moved.saturating_add(self.cached.upload_bytes);
            self.ws = GpuGroupPcgWorkspace::new(&self.stream, op.dof_per_group())?;
            self.group_rhs.resize(op.dof_per_group(), 0.0);
            self.phi0_cell.resize(op.n_cells * op.n_groups, 0.0);
        }
        let (inner_tol, allow_upscatter, max_inner) = inner_cfg;
        let total = op.total_dof();
        let dof_g = op.dof_per_group();
        if rhs.len() != total || x_out.len() != total {
            return Err(SolverErr::InvalidInput(
                "GpuCmfdSweeper vector length mismatch".to_owned(),
            ));
        }
        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            x_out.fill(0.0);
            return Ok(());
        }
        match x_init {
            Some(init) if init.len() == total => {
                x_out.copy_from_slice(init);
                op.init_phi0_cell_cache(x_out, &mut self.phi0_cell)?;
            }
            _ => {
                x_out.fill(0.0);
                self.phi0_cell.fill(0.0);
            }
        }
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };
        let ng = op.n_groups;

        for _ in 0..max_sweeps {
            for step in 0..ng {
                let g = if adjoint { ng - 1 - step } else { step };
                let g_off = g * dof_g;
                self.group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                op.accumulate_offdiag_scatter_cached(
                    adjoint,
                    g,
                    &self.phi0_cell,
                    &mut self.group_rhs,
                )?;
                let _ = self.sp3.solve_within_group_cached_pcg_f64(
                    &self.stream,
                    &mut self.cached,
                    g,
                    &self.group_rhs,
                    &mut x_out[g_off..g_off + dof_g],
                    within_tol,
                    max_inner,
                    &mut self.ws,
                    &mut self.bytes_moved,
                )?;
                op.update_phi0_cell_cache_group(
                    &x_out[g_off..g_off + dof_g],
                    g,
                    &mut self.phi0_cell,
                )?;
            }
            if !allow_upscatter {
                return Ok(());
            }
            let mx = if adjoint {
                op.apply_m_transpose(x_out)?
            } else {
                op.apply_m(x_out)?
            };
            let res_norm = rhs
                .iter()
                .zip(&mx)
                .map(|(bi, yi)| (bi - yi).powi(2))
                .sum::<f64>()
                .sqrt();
            if res_norm <= upscat_tol * 4.0 * b_norm {
                return Ok(());
            }
        }
        Err(SolverErr::NonConverged(
            "GpuCmfdSweeper upscatter Gauss-Seidel sweep did not converge".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::CsrMatrixF64;
    use atome_mesh::{BoundaryCond, RzMesh};
    use atome_neutronics::{PrecondKind, normalize_power};

    #[test]
    fn uniform_positive_flux_seed_sp3_has_positive_scalar_flux() {
        let n_cells = 16_usize;
        let phi = uniform_positive_flux_seed(TransportMode::TransportSp3, n_cells * 4);
        assert_eq!(phi.len(), n_cells * 4);
        for k in 0..(n_cells * 2) {
            let scalar = phi[2 * k] - 2.0 * phi[2 * k + 1];
            assert!((scalar - 1.0).abs() <= 1.0e-15);
        }
        let all_ones = vec![1.0_f64; n_cells * 4];
        assert!((all_ones[0] - 2.0 * all_ones[1] + 1.0).abs() <= 1.0e-15);
    }

    #[test]
    fn canonicalize_flux_sign_flips_negative_sp3_eigenvector() -> Result<(), SolverErr> {
        let mesh = RzMesh::new(
            vec![0.0, 5.0, 10.0],
            vec![0.0, 10.0],
            vec![0, 0],
            BoundaryCond::Albedo(vec![0.0]),
        )?;
        let xs = MacroXsField {
            n_cells: 2,
            n_groups: 1,
            delayed_groups: 1,
            sig_t: vec![0.3; 2],
            sig_tr: vec![0.25; 2],
            sig_t2: vec![0.4; 2],
            d0: vec![1.3; 2],
            d2: vec![0.6; 2],
            sig_a: vec![0.05; 2],
            nu_sig_f: vec![0.08; 2],
            kappa_prompt_sig_f: vec![1.2e-12; 2],
            kappa_decay_sig_f: vec![0.5e-13; 2],
            chi: vec![1.0; 2],
            chi_p: vec![1.0; 2],
            chi_d: vec![1.0; 2],
            beta_i: vec![0.0035; 2],
            inv_vel: vec![1.0e-7; 2],
            sig_s0_cells: vec![
                CsrMatrixF64 {
                    n_rows: 1,
                    n_cols: 1,
                    indptr: vec![0, 1],
                    indices: vec![0],
                    values: vec![0.25],
                };
                2
            ],
        };
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )?;
        let mut phi = FluxVec(vec![-2.0, 0.2, -1.5, 0.1]);
        assert!(normalize_power(&op, &phi, 1.0e6).is_err());

        canonicalize_flux_sign(&op, &mut phi.0);
        for c in 0..op.n_cells {
            assert!(op.scalar_flux_at(&phi.0, 0, c) > 0.0);
        }
        let norm = normalize_power(&op, &phi, 1.0e6)?;
        assert!(op.scalar_flux_at(&norm.0, 0, 0) > 0.0);
        Ok(())
    }
}
