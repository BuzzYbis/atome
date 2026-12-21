// SPDX-License-Identifier: MIT

//! GPU `SP3` `2x2` BSR kernel launchers, fused within-group PCG linear solvers, and
//! full-core pin-power reconstruction (`--features cuda`).

use std::sync::Arc;

use atome_data::Bsr2x2MatrixF64;
use cudarc::driver::{CudaSlice, CudaStream, CudaView};

use super::cache::{
    CachedBsrOperator, DevDiagInvRef, DevGroupBsrRef, GpuCmfdBuffers,
    GpuGroupPcgWorkspace, PCG_BATCH_ITERS, PCG_REDUCE_MAX_BLOCKS, WARM_PCG_BATCH_CAP,
    validate_reconstruct_pins_inputs, validate_sp3_csr_i32,
};
use super::gpu_pcg_fused_enabled;
use super::scatter::GpuDedupScatter;
use crate::CudaError;

// - structures section                                                               - //

/// Group-solve stopping parameters shared by within-group GPU PCG routines.
pub(super) struct PcgSolveParams {
    pub(super) group: usize,
    pub(super) warm_init: bool,
    pub(super) tol: f64,
    pub(super) max_iters: usize,
}

/// Cumulative host-device `PCIe` and analytical device-DRAM byte counters updated by PCG solves.
pub(super) struct PcgByteCounters<'a> {
    pub(super) pcie_bytes: &'a mut usize,
    pub(super) device_bytes: &'a mut usize,
}

/// Borrowed device operands for [`GpuSp3Solver::launch_group_scatter_rhs`].
pub(super) struct ScatterRhsInputs<'a> {
    pub(super) n_cells: usize,
    pub(super) n_groups: usize,
    pub(super) group: usize,
    pub(super) d_rhs_all: &'a CudaSlice<f64>,
    pub(super) dedup: &'a GpuDedupScatter,
    pub(super) d_phi0_cell: &'a CudaSlice<f64>,
}

/// Live `cudarc` `SP3` BSR & pin-reconstruction solver (`--features cuda`).
pub struct GpuSp3Solver<'a> {
    pub(super) rt: &'a crate::context::CudaRuntime,
    pub(super) lib: &'a crate::kernels::GpuKernelLibrary,
}

impl<'a> GpuSp3Solver<'a> {
    // constructors
    /// Creates a GPU `SP3` solver bound to `rt` and `lib`.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    // functions
    /// Launches the FP64 `2x2` BSR within-group `SpMV` kernel `d_y = A d_x`.
    pub(super) fn launch_bsr_spmv(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        bsr_dev: (&CudaSlice<i32>, &CudaSlice<i32>, &CudaSlice<f64>),
        d_x: &CudaSlice<f64>,
        d_y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let (d_rp, d_ci, d_vals) = bsr_dev;
        let nc_i = atome_kernel::launch::i32_count(n_cells)
            .ok_or_else(|| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        let nnz = d_ci.len();
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_f64,
            "sp3_bsr2x2_spmv_f64",
        )?
        .int(&nc_i)
        .src_i32(d_rp, n_cells + 1)
        .src_i32(d_ci, nnz)
        .src_f64(d_vals, nnz * 4)
        .src_f64(d_x, n_cells * 2)
        .dst_f64(d_y, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches compact or full-BSR FP64 within-group `SpMV` `d_y = A d_x`.
    pub(super) fn launch_bsr_or_compact_spmv(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        bsr_dev: &DevGroupBsrRef<'_>,
        d_x: &CudaSlice<f64>,
        d_y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let Some(cp) = bsr_dev.compact else {
            return self.launch_bsr_spmv(
                stream,
                n_cells,
                (bsr_dev.rp, bsr_dev.ci, bsr_dev.vals),
                d_x,
                d_y,
            );
        };
        let nc_i = atome_kernel::launch::i32_count(n_cells)
            .ok_or_else(|| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        let vals_len = n_cells * 4 + cp.n_off * 2;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_compact_spmv_f64,
            "sp3_compact_spmv_f64",
        )?
        .int(&nc_i)
        .src_i32(cp.off_ptr, n_cells + 1)
        .src_i32(cp.lower_end, n_cells)
        .src_i32(cp.off_cols, cp.n_off)
        .src_f64(bsr_dev.vals, vals_len)
        .src_f64(d_x, n_cells * 2)
        .dst_f64(d_y, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches compact or full-BSR `SpMV` directly against a group `CudaView<f64>` sub-slice.
    pub(super) fn launch_bsr_or_compact_spmv_view(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        bsr_dev: &DevGroupBsrRef<'_>,
        d_x: &CudaView<'_, f64>,
        d_y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let Some(cp) = bsr_dev.compact else {
            return self.launch_bsr_spmv_view(
                stream,
                n_cells,
                (bsr_dev.rp, bsr_dev.ci, bsr_dev.vals),
                d_x,
                d_y,
            );
        };
        let nc_i = atome_kernel::launch::i32_count(n_cells)
            .ok_or_else(|| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        let vals_len = n_cells * 4 + cp.n_off * 2;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_compact_spmv_f64,
            "sp3_compact_spmv_f64",
        )?
        .int(&nc_i)
        .src_i32(cp.off_ptr, n_cells + 1)
        .src_i32(cp.lower_end, n_cells)
        .src_i32(cp.off_cols, cp.n_off)
        .src_f64(bsr_dev.vals, vals_len)
        .src_f64_view(d_x, n_cells * 2)
        .dst_f64(d_y, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches `sp3_bsr2x2_spmv_f64` directly against a group `CudaView<f64>` sub-slice without
    /// intermediate per-group `memcpy_dtod`.
    pub(super) fn launch_bsr_spmv_view(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        bsr_dev: (&CudaSlice<i32>, &CudaSlice<i32>, &CudaSlice<f64>),
        d_x: &CudaView<'_, f64>,
        d_y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let (d_rp, d_ci, d_vals) = bsr_dev;
        let nc_i = atome_kernel::launch::i32_count(n_cells)
            .ok_or_else(|| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        let nnz = d_ci.len();
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_f64,
            "sp3_bsr2x2_spmv_f64",
        )?
        .int(&nc_i)
        .src_i32(d_rp, n_cells + 1)
        .src_i32(d_ci, nnz)
        .src_f64(d_vals, nnz * 4)
        .src_f64_view(d_x, n_cells * 2)
        .dst_f64(d_y, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches the FP32 `2x2` block-diagonal inverse preconditioner widened to FP64.
    fn launch_diag_precond(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        d_inv_f32: &CudaSlice<f32>,
        d_r: &CudaSlice<f64>,
        d_z: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("n_cells overflow".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_diag_precond_f32_f64,
            "sp3_bsr2x2_diag_precond_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(d_inv_f32, n_cells * 4)
        .src_f64(d_r, n_cells * 2)
        .dst_f64(d_z, n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
    }

    /// Launches the FP64 vector update `d_y += alpha * d_x`.
    fn launch_axpy(
        &self,
        stream: &Arc<CudaStream>,
        n: usize,
        alpha: f64,
        d_x: &CudaSlice<f64>,
        d_y: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let n_i = i32::try_from(n)
            .map_err(|_| CudaError::InvalidInput("axpy len".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_vec_axpy_f64,
            "sp3_vec_axpy_f64",
        )?
        .int(&n_i)
        .real(&alpha)
        .src_f64(d_x, n)
        .dst_f64(d_y, n)
        .launch(crate::kernels::checked_grid_1d(n, 256)?, 256)
    }

    /// Launches fused FP32 diagonal preconditioning plus `<r,r>` and `<r,z>` block partial dots.
    fn launch_precond_and_dots_async(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        d_inv_f32: &CudaSlice<f32>,
        d_r: &CudaSlice<f64>,
        d_z: &mut CudaSlice<f64>,
        d_part: &mut CudaSlice<f64>,
    ) -> Result<u32, CudaError> {
        let nc_i = atome_kernel::launch::i32_count(n_cells)
            .ok_or_else(|| CudaError::InvalidInput("precond_dots n_cells".to_owned()))?;
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(1024);
        let grid_x = atome_kernel::launch::reduce_launch_grid(n_cells, max_g)
            .ok_or_else(|| CudaError::InvalidInput("empty reduction cap".to_owned()))?;
        let gx_u = atome_kernel::cast::u32_to_usize(grid_x);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_precond_and_dots_f32_f64,
            "sp3_precond_and_dots_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(d_inv_f32, n_cells * 4)
        .src_f64(d_r, n_cells * 2)
        .dst_f64(d_z, n_cells * 2)
        .dst_f64(d_part, 2 * gx_u)
        .launch(grid_x, 256)?;
        Ok(grid_x)
    }

    /// Reduces initial `<r,r>`/`<r,z>` block partials into `d_scalars` using host `thresh_sq`.
    fn launch_pcg_init_scalars(
        &self,
        stream: &Arc<CudaStream>,
        n_blocks: u32,
        thresh_sq: f64,
        d_part: &CudaSlice<f64>,
        d_scalars: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nb_i = i32::try_from(n_blocks)
            .map_err(|_| CudaError::InvalidInput("pcg_init n_blocks".to_owned()))?;
        let nb_u = atome_kernel::cast::u32_to_usize(n_blocks);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_init_scalars_f64,
            "sp3_pcg_init_scalars_f64",
        )?
        .int(&nb_i)
        .real(&thresh_sq)
        .src_f64(d_part, 2 * nb_u)
        .dst_f64(d_scalars, 8)
        .launch(1, 256)
    }

    /// Launches fused residual, FP32 preconditioning, `(bb, rr, rz)` partial dots, and device
    /// tolerance initialization (`d_scalars[2]`).
    fn launch_init_res_precond_tol_async(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        cold_start: bool,
        tol: f64,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<u32, CudaError> {
        let nc_i = atome_kernel::launch::i32_count(n_cells).ok_or_else(|| {
            CudaError::InvalidInput("init_res n_cells overflow".to_owned())
        })?;
        let cold_i: i32 = i32::from(cold_start);
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(1024);
        let grid_x = atome_kernel::launch::reduce_launch_grid(n_cells, max_g)
            .ok_or_else(|| CudaError::InvalidInput("empty reduction cap".to_owned()))?;
        let nb_i = i32::try_from(grid_x).map_err(|_| {
            CudaError::InvalidInput("init_res n_blocks overflow".to_owned())
        })?;
        let gx_u = atome_kernel::cast::u32_to_usize(grid_x);
        let ndof = n_cells * 2;
        match (bsr_dev.compact, &bsr_dev.inv) {
            (Some(cp), DevDiagInvRef::F32(inv)) => {
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_compact_pcg_init_res_precond_f32_f64,
                    "sp3_compact_pcg_init_res_precond_f32_f64",
                )?
                .int(&nc_i)
                .int(&cold_i)
                .src_i32(cp.off_ptr, n_cells + 1)
                .src_i32(cp.lower_end, n_cells)
                .src_i32(cp.off_cols, cp.n_off)
                .src_f64(bsr_dev.vals, n_cells * 4 + cp.n_off * 2)
                .src_f32(inv, n_cells * 4)
                .src_f64(&ws.b, ndof)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.p, ndof)
                .dst_f64(&mut ws.part, 3 * gx_u)
                .launch(grid_x, 256)?;
            }
            (Some(cp), DevDiagInvRef::F64(inv)) => {
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_compact_pcg_init_res_precond_f64_f64,
                    "sp3_compact_pcg_init_res_precond_f64_f64",
                )?
                .int(&nc_i)
                .int(&cold_i)
                .src_i32(cp.off_ptr, n_cells + 1)
                .src_i32(cp.lower_end, n_cells)
                .src_i32(cp.off_cols, cp.n_off)
                .src_f64(bsr_dev.vals, n_cells * 4 + cp.n_off * 2)
                .src_f64(inv, n_cells * 4)
                .src_f64(&ws.b, ndof)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.p, ndof)
                .dst_f64(&mut ws.part, 3 * gx_u)
                .launch(grid_x, 256)?;
            }
            (None, DevDiagInvRef::F32(inv)) => {
                let nnz = bsr_dev.ci.len();
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_pcg_init_res_precond_f32_f64,
                    "sp3_pcg_init_res_precond_f32_f64",
                )?
                .int(&nc_i)
                .int(&cold_i)
                .src_i32(bsr_dev.rp, n_cells + 1)
                .src_i32(bsr_dev.ci, nnz)
                .src_f64(bsr_dev.vals, nnz * 4)
                .src_f32(inv, n_cells * 4)
                .src_f64(&ws.b, ndof)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.p, ndof)
                .dst_f64(&mut ws.part, 3 * gx_u)
                .launch(grid_x, 256)?;
            }
            (None, DevDiagInvRef::F64(inv)) => {
                let nnz = bsr_dev.ci.len();
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_pcg_init_res_precond_f64_f64,
                    "sp3_pcg_init_res_precond_f64_f64",
                )?
                .int(&nc_i)
                .int(&cold_i)
                .src_i32(bsr_dev.rp, n_cells + 1)
                .src_i32(bsr_dev.ci, nnz)
                .src_f64(bsr_dev.vals, nnz * 4)
                .src_f64(inv, n_cells * 4)
                .src_f64(&ws.b, ndof)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.p, ndof)
                .dst_f64(&mut ws.part, 3 * gx_u)
                .launch(grid_x, 256)?;
            }
        }

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_init_scalars_tol_f64,
            "sp3_pcg_init_scalars_tol_f64",
        )?
        .int(&nb_i)
        .real(&tol)
        .src_f64(&ws.part, 3 * gx_u)
        .dst_f64(&mut ws.d_scalars, 8)
        .launch(1, 256)?;
        Ok(grid_x)
    }

    /// Populates the group-major scalar flux cache `d_phi0_cell[g * n_cells + cell]` from `d_x_all`.
    pub(super) fn launch_init_phi0_cell_all(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        n_groups: usize,
        d_x_all: &CudaSlice<f64>,
        d_phi0_cell: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(n_cells).map_err(|_| {
            CudaError::InvalidInput("init_phi0 n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(n_groups).map_err(|_| {
            CudaError::InvalidInput("init_phi0 n_groups overflow".to_owned())
        })?;
        let total = n_cells.saturating_mul(n_groups);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_init_phi0_cell_all_f64,
            "sp3_init_phi0_cell_all_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .src_f64(d_x_all, total * 2)
        .dst_f64(d_phi0_cell, total)
        .launch(crate::kernels::checked_grid_1d(total, 256)?, 256)
    }

    /// Builds group `inp.group`'s RHS on device by adding deduplicated off-diagonal in-scatter.
    pub(super) fn launch_group_scatter_rhs(
        &self,
        stream: &Arc<CudaStream>,
        inp: &ScatterRhsInputs<'_>,
        d_b_g: &mut CudaSlice<f64>,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(inp.n_cells).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(inp.n_groups).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs n_groups overflow".to_owned())
        })?;
        let g_i = i32::try_from(inp.group).map_err(|_| {
            CudaError::InvalidInput("scatter_rhs group overflow".to_owned())
        })?;
        let total = atome_kernel::launch::checked_extent2(inp.n_cells, inp.n_groups)
            .ok_or_else(|| {
                CudaError::InvalidInput("scatter_rhs cell*group overflow".to_owned())
            })?;
        let indptr_need =
            atome_kernel::launch::checked_extent2(inp.dedup.n_mats, inp.n_groups)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    CudaError::InvalidInput("scatter_rhs mat_indptr overflow".to_owned())
                })?;
        let mat_nnz = inp.dedup.d_mat_other.len();
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_group_scatter_rhs_f64,
            "sp3_group_scatter_rhs_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_f64(inp.d_rhs_all, total * 2)
        .src_f64(&inp.dedup.d_cell_volumes, inp.n_cells)
        .src_i32(&inp.dedup.d_cell_mat_id, inp.n_cells)
        .src_i32(&inp.dedup.d_mat_indptr, indptr_need)
        .src_i32(&inp.dedup.d_mat_other, mat_nnz)
        .src_f64(&inp.dedup.d_mat_vals, mat_nnz)
        .src_f64(inp.d_phi0_cell, total)
        .dst_f64(d_b_g, inp.n_cells * 2)
        .launch(crate::kernels::checked_grid_1d(inp.n_cells, 256)?, 256)
    }

    /// Copies solved group flux `d_x_g` into `bufs.d_x_all[group]` and refreshes
    /// `bufs.d_phi0_cell[group * n_cells + i]`.
    fn launch_update_phi0_group(
        &self,
        stream: &Arc<CudaStream>,
        group: usize,
        d_x_g: &CudaSlice<f64>,
        bufs: &mut GpuCmfdBuffers,
    ) -> Result<(), CudaError> {
        let nc_i = i32::try_from(bufs.n_cells).map_err(|_| {
            CudaError::InvalidInput("upd_phi0 n_cells overflow".to_owned())
        })?;
        let ng_i = i32::try_from(bufs.n_groups).map_err(|_| {
            CudaError::InvalidInput("upd_phi0 n_groups overflow".to_owned())
        })?;
        let g_i = i32::try_from(group)
            .map_err(|_| CudaError::InvalidInput("upd_phi0 group overflow".to_owned()))?;
        let total = bufs.n_cells.saturating_mul(bufs.n_groups);
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_update_phi0_group_f64,
            "sp3_update_phi0_group_f64",
        )?
        .int(&nc_i)
        .int(&ng_i)
        .int(&g_i)
        .src_f64(d_x_g, bufs.n_cells * 2)
        .dst_f64(&mut bufs.d_phi0_cell, total)
        .dst_f64(&mut bufs.d_x_all, total * 2)
        .launch(crate::kernels::checked_grid_1d(bufs.n_cells, 256)?, 256)
    }

    /// Zeroes the fused kernels' arrival counter before a solve's iterations: every launch leaves
    /// it at zero, and this keeps a launch aborted by an earlier error from poisoning later solves.
    fn reset_pcg_ticket(
        stream: &Arc<CudaStream>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        stream
            .memset_zeros(&mut ws.ticket)
            .map_err(|e| CudaError::Device(format!("pcg ticket reset: {e:?}")))
    }

    /// One PCG iteration in three launches ([`gpu_pcg_fused_enabled`]): `SpMV` with `<p, A p>` and
    /// `alpha`, then the `x`/`r` update with the preconditioner, `<r,r>`/`<r,z>` and `beta` (device
    /// tolerance when `thresh_sq` is `None`), then `p = z + beta p`.
    fn launch_pcg_fused_step(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: Option<f64>,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        let ndof = n_cells * 2;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("pcg step n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("pcg step ndof".to_owned()))?;
        let grid_vec = crate::kernels::checked_grid_1d(ndof, 256)?;
        let gx_u = atome_kernel::cast::u32_to_usize(grid_red);
        let devtol_i = i32::from(thresh_sq.is_none());
        let tsq = thresh_sq.unwrap_or(0.0);
        if let Some(cp) = bsr_dev.compact {
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_compact_spmv_dot_alpha_f64,
                "sp3_compact_spmv_dot_alpha_f64",
            )?
            .int(&nc_i)
            .src_i32(cp.off_ptr, n_cells + 1)
            .src_i32(cp.lower_end, n_cells)
            .src_i32(cp.off_cols, cp.n_off)
            .src_f64(bsr_dev.vals, n_cells * 4 + cp.n_off * 2)
            .src_f64(&ws.p, ndof)
            .dst_f64(&mut ws.d_scalars, 8)
            .dst_f64(&mut ws.ap, ndof)
            .dst_f64(&mut ws.part, gx_u)
            .dst_i32(&mut ws.ticket, 1)
            .launch(grid_red, 256)?;
        } else {
            let nnz = bsr_dev.ci.len();
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_bsr2x2_spmv_dot_alpha_f64,
                "sp3_bsr2x2_spmv_dot_alpha_f64",
            )?
            .int(&nc_i)
            .src_i32(bsr_dev.rp, n_cells + 1)
            .src_i32(bsr_dev.ci, nnz)
            .src_f64(bsr_dev.vals, nnz * 4)
            .src_f64(&ws.p, ndof)
            .dst_f64(&mut ws.d_scalars, 8)
            .dst_f64(&mut ws.ap, ndof)
            .dst_f64(&mut ws.part, gx_u)
            .dst_i32(&mut ws.ticket, 1)
            .launch(grid_red, 256)?;
        }

        match bsr_dev.inv {
            DevDiagInvRef::F32(inv) => {
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_pcg_xr_precond_dots_beta_f32_f64,
                    "sp3_pcg_xr_precond_dots_beta_f32_f64",
                )?
                .int(&nc_i)
                .int(&devtol_i)
                .real(&tsq)
                .src_f32(inv, n_cells * 4)
                .src_f64(&ws.p, ndof)
                .src_f64(&ws.ap, ndof)
                .dst_f64(&mut ws.d_scalars, 8)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.part, 2 * gx_u)
                .dst_i32(&mut ws.ticket, 1)
                .launch(grid_red, 256)?;
            }
            DevDiagInvRef::F64(inv) => {
                crate::launch::CheckedLaunch::new(
                    stream,
                    &self.lib.sp3_pcg_xr_precond_dots_beta_f64_f64,
                    "sp3_pcg_xr_precond_dots_beta_f64_f64",
                )?
                .int(&nc_i)
                .int(&devtol_i)
                .real(&tsq)
                .src_f64(inv, n_cells * 4)
                .src_f64(&ws.p, ndof)
                .src_f64(&ws.ap, ndof)
                .dst_f64(&mut ws.d_scalars, 8)
                .dst_f64(&mut ws.x, ndof)
                .dst_f64(&mut ws.r, ndof)
                .dst_f64(&mut ws.z, ndof)
                .dst_f64(&mut ws.part, 2 * gx_u)
                .dst_i32(&mut ws.ticket, 1)
                .launch(grid_red, 256)?;
            }
        }

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_update_p_dev_f64,
            "sp3_pcg_update_p_dev_f64",
        )?
        .int(&ndof_i)
        .src_f64(&ws.d_scalars, 8)
        .src_f64(&ws.z, ndof)
        .dst_f64(&mut ws.p, ndof)
        .launch(grid_vec, 256)
    }

    /// Dispatches one PCG iteration through either the 3-launch fused path or the 5-launch
    /// legacy sequence (`ATOME_GPU_PCG_FUSED=0`).
    fn launch_pcg_batch_step_inner(
        &self,
        stream: &Arc<CudaStream>,
        n_cells: usize,
        grid_red: u32,
        thresh_sq: Option<f64>,
        bsr_dev: &DevGroupBsrRef<'_>,
        ws: &mut GpuGroupPcgWorkspace,
    ) -> Result<(), CudaError> {
        if gpu_pcg_fused_enabled()
            || matches!(bsr_dev.inv, DevDiagInvRef::F64(_))
            || bsr_dev.compact.is_some()
        {
            return self.launch_pcg_fused_step(
                stream, n_cells, grid_red, thresh_sq, bsr_dev, ws,
            );
        }
        let DevDiagInvRef::F32(inv_f32) = bsr_dev.inv else {
            return Err(CudaError::InvalidInput(
                "legacy 5-launch PCG requires f32 preconditioner".to_owned(),
            ));
        };
        let ndof = n_cells * 2;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("pcg step n_cells".to_owned()))?;
        let ndof_i = i32::try_from(ndof)
            .map_err(|_| CudaError::InvalidInput("pcg step ndof".to_owned()))?;
        let nb_i = i32::try_from(grid_red)
            .map_err(|_| CudaError::InvalidInput("pcg step n_blocks".to_owned()))?;
        let grid_vec = crate::kernels::checked_grid_1d(ndof, 256)?;
        let gx_u = atome_kernel::cast::u32_to_usize(grid_red);
        let nnz = bsr_dev.ci.len();

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_bsr2x2_spmv_and_dot_dev_f64,
            "sp3_bsr2x2_spmv_and_dot_dev_f64",
        )?
        .int(&nc_i)
        .src_i32(bsr_dev.rp, n_cells + 1)
        .src_i32(bsr_dev.ci, nnz)
        .src_f64(bsr_dev.vals, nnz * 4)
        .src_f64(&ws.p, ndof)
        .src_f64(&ws.d_scalars, 8)
        .dst_f64(&mut ws.ap, ndof)
        .dst_f64(&mut ws.part, gx_u)
        .launch(grid_red, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_finalize_alpha_f64,
            "sp3_pcg_finalize_alpha_f64",
        )?
        .int(&nb_i)
        .src_f64(&ws.part, gx_u)
        .dst_f64(&mut ws.d_scalars, 8)
        .launch(1, 256)?;

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_xr_precond_dots_dev_f32_f64,
            "sp3_pcg_xr_precond_dots_dev_f32_f64",
        )?
        .int(&nc_i)
        .src_f32(inv_f32, n_cells * 4)
        .src_f64(&ws.p, ndof)
        .src_f64(&ws.ap, ndof)
        .src_f64(&ws.d_scalars, 8)
        .dst_f64(&mut ws.x, ndof)
        .dst_f64(&mut ws.r, ndof)
        .dst_f64(&mut ws.z, ndof)
        .dst_f64(&mut ws.part, 2 * gx_u)
        .launch(grid_red, 256)?;

        if let Some(tsq) = thresh_sq {
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_pcg_finalize_beta_f64,
                "sp3_pcg_finalize_beta_f64",
            )?
            .int(&nb_i)
            .real(&tsq)
            .src_f64(&ws.part, 2 * gx_u)
            .dst_f64(&mut ws.d_scalars, 8)
            .launch(1, 256)?;
        } else {
            crate::launch::CheckedLaunch::new(
                stream,
                &self.lib.sp3_pcg_finalize_beta_devtol_f64,
                "sp3_pcg_finalize_beta_devtol_f64",
            )?
            .int(&nb_i)
            .src_f64(&ws.part, 2 * gx_u)
            .dst_f64(&mut ws.d_scalars, 8)
            .launch(1, 256)?;
        }

        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.sp3_pcg_update_p_dev_f64,
            "sp3_pcg_update_p_dev_f64",
        )?
        .int(&ndof_i)
        .src_f64(&ws.d_scalars, 8)
        .src_f64(&ws.z, ndof)
        .dst_f64(&mut ws.p, ndof)
        .launch(grid_vec, 256)
    }

    /// Evaluates single-case `y = A x` (`FP64`) and `z = P^{-1} x` (`FP32` diagonal inverse)
    /// for CPU-oracle Suite 1 parity (`spmv_1g_33g_tri1`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatch or CUDA driver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "public Suite 1 SpMV oracle verification API accepts CSR/BSR arrays, preconditioner, and probe x"
    )]
    pub fn spmv_and_precond_f64(
        &self,
        n_cells: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        values_f64: &[f64],
        diag_inv_f32: &[f32],
        x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, usize), CudaError> {
        validate_sp3_csr_i32(n_cells, row_ptr, col_idx)?;
        let ndof = atome_kernel::launch::checked_extent2(n_cells, 2)
            .ok_or_else(|| CudaError::InvalidInput("spmv ndof overflow".to_owned()))?;
        if values_f64.len() != col_idx.len() * 4
            || diag_inv_f32.len() != n_cells * 4
            || x.len() != ndof
        {
            return Err(CudaError::InvalidInput(
                "spmv_and_precond_f64 dimension mismatch".to_owned(),
            ));
        }
        let stream = self.rt.context().default_stream();
        let d_rp = stream
            .clone_htod(row_ptr)
            .map_err(|e| CudaError::Device(format!("spmv htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::Device(format!("spmv htod ci: {e:?}")))?;
        let d_vals = stream
            .clone_htod(values_f64)
            .map_err(|e| CudaError::Device(format!("spmv htod vals: {e:?}")))?;
        let d_inv = stream
            .clone_htod(diag_inv_f32)
            .map_err(|e| CudaError::Device(format!("spmv htod inv: {e:?}")))?;
        let d_x = stream
            .clone_htod(x)
            .map_err(|e| CudaError::Device(format!("spmv htod x: {e:?}")))?;
        let mut d_y = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::Device(format!("spmv alloc y: {e:?}")))?;
        let mut d_z = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::Device(format!("spmv alloc z: {e:?}")))?;

        self.launch_bsr_spmv(&stream, n_cells, (&d_rp, &d_ci, &d_vals), &d_x, &mut d_y)?;
        self.launch_diag_precond(&stream, n_cells, &d_inv, &d_x, &mut d_z)?;

        let y = stream
            .clone_dtoh(&d_y)
            .map_err(|e| CudaError::Device(format!("spmv dtoh y: {e:?}")))?;
        let z = stream
            .clone_dtoh(&d_z)
            .map_err(|e| CudaError::Device(format!("spmv dtoh z: {e:?}")))?;
        let bytes = (row_ptr.len() + col_idx.len()) * 4
            + (values_f64.len() + ndof * 3) * 8
            + diag_inv_f32.len() * 4;
        Ok((y, z, bytes))
    }

    /// Solves one within-group `SP3` system `A_g x = b_host` using cached device BSR storage and
    /// host-supplied RHS/flux vectors.
    pub(super) fn solve_within_group_cached_pcg_f64(
        &self,
        stream: &Arc<CudaStream>,
        cached: &mut CachedBsrOperator,
        params: &PcgSolveParams,
        (b_host, x_host): (&[f64], &mut [f64]),
        ws: &mut GpuGroupPcgWorkspace,
        counters: &mut PcgByteCounters<'_>,
    ) -> Result<usize, CudaError> {
        let n_cells = cached.n_cells;
        let ndof = n_cells * 2;
        if b_host.len() != ndof || x_host.len() != ndof {
            return Err(CudaError::InvalidInput(
                "within-group GPU PCG buffer mismatch".to_owned(),
            ));
        }
        let b_norm = b_host.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            x_host.fill(0.0);
            return Ok(0);
        }
        let nnz_blocks = cached.nnz_blocks;
        let bsr_dev =
            cached.prepare_group(self.lib, stream, params.group, counters.pcie_bytes)?;
        let x_is_zero = x_host.iter().all(|&v| v == 0.0);
        stream
            .memcpy_htod(b_host, &mut ws.r)
            .map_err(|e| CudaError::Device(format!("pcg htod r: {e:?}")))?;
        *counters.pcie_bytes = counters.pcie_bytes.saturating_add(b_host.len() * 8);
        if x_is_zero {
            stream
                .memset_zeros(&mut ws.x)
                .map_err(|e| CudaError::Device(format!("pcg zero x: {e:?}")))?;
        } else {
            stream
                .memcpy_htod(x_host, &mut ws.x)
                .map_err(|e| CudaError::Device(format!("pcg htod x: {e:?}")))?;
            *counters.pcie_bytes = counters.pcie_bytes.saturating_add(x_host.len() * 8);
            self.launch_bsr_or_compact_spmv(
                stream, n_cells, &bsr_dev, &ws.x, &mut ws.ap,
            )?;
            self.launch_axpy(stream, ndof, -1.0, &ws.ap, &mut ws.r)?;
        }

        let DevDiagInvRef::F32(inv_f32) = bsr_dev.inv else {
            return Err(CudaError::InvalidInput(
                "host-RHS cached GPU PCG requires f32 preconditioner".to_owned(),
            ));
        };
        let grid_red = self.launch_precond_and_dots_async(
            stream,
            n_cells,
            inv_f32,
            &ws.r,
            &mut ws.z,
            &mut ws.part,
        )?;
        let thresh = (params.tol * b_norm).max(1.0e-30);
        let thresh_sq = thresh * thresh;
        self.launch_pcg_init_scalars(
            stream,
            grid_red,
            thresh_sq,
            &ws.part,
            &mut ws.d_scalars,
        )?;
        stream
            .memcpy_dtod(&ws.z, &mut ws.p)
            .map_err(|e| CudaError::Device(format!("pcg dtod p: {e:?}")))?;

        let active_iters = self.run_pcg_batches(
            stream,
            (n_cells, grid_red),
            (params.group, params.max_iters, PCG_BATCH_ITERS, false),
            Some(thresh_sq),
            (&bsr_dev, ws),
            counters.pcie_bytes,
        )?;

        if active_iters > 0 {
            stream
                .memcpy_dtoh(&ws.x, x_host)
                .map_err(|e| CudaError::Device(format!("pcg dtoh x: {e:?}")))?;
            *counters.pcie_bytes = counters.pcie_bytes.saturating_add(x_host.len() * 8);
        }
        let mat_bytes = match bsr_dev.compact {
            Some(cp) => n_cells * 32 + cp.n_off * 20 + (n_cells + 1) * 4 + n_cells * 4,
            None => nnz_blocks * 36 + (n_cells + 1) * 4,
        };
        let iter_bytes = mat_bytes + n_cells * 16 + ndof * 88;
        let init_vec_bytes = if x_is_zero {
            ndof * 32
        } else {
            ndof * 48 + mat_bytes
        };
        *counters.device_bytes = counters
            .device_bytes
            .saturating_add(init_vec_bytes)
            .saturating_add(active_iters.saturating_mul(iter_bytes));
        Ok(active_iters)
    }

    /// Solves one within-group `SP3` system directly on device: assembles RHS from deduplicated
    /// scatter, runs adaptive-batch PCG with device tolerance, and updates `d_phi0_cell`/`d_x_all`.
    pub(super) fn solve_within_group_device_pcg_f64(
        &self,
        stream: &Arc<CudaStream>,
        cached: &mut CachedBsrOperator,
        params: &PcgSolveParams,
        dedup: &GpuDedupScatter,
        (bufs, ws): (&mut GpuCmfdBuffers, &mut GpuGroupPcgWorkspace),
        counters: &mut PcgByteCounters<'_>,
    ) -> Result<usize, CudaError> {
        let n_cells = cached.n_cells;
        let n_groups = cached.n_groups;
        let ndof = n_cells * 2;
        let nnz_blocks = cached.nnz_blocks;
        let inv_cell_bytes = cached.precond.bytes_per_cell();
        if params.warm_init {
            let g_off = params.group * ndof;
            stream
                .memcpy_dtod(&bufs.d_x_all.slice(g_off..g_off + ndof), &mut ws.x)
                .map_err(|e| CudaError::Device(format!("dev_pcg dtod x: {e:?}")))?;
        }
        self.launch_group_scatter_rhs(
            stream,
            &ScatterRhsInputs {
                n_cells,
                n_groups,
                group: params.group,
                d_rhs_all: &bufs.d_rhs_all,
                dedup,
                d_phi0_cell: &bufs.d_phi0_cell,
            },
            &mut ws.b,
        )?;
        let bsr_dev =
            cached.prepare_group(self.lib, stream, params.group, counters.pcie_bytes)?;
        let grid_red = self.launch_init_res_precond_tol_async(
            stream,
            n_cells,
            !params.warm_init,
            params.tol,
            &bsr_dev,
            ws,
        )?;

        let init_step = if params.warm_init {
            3_usize
        } else {
            PCG_BATCH_ITERS
        };
        let active_iters = self.run_pcg_batches(
            stream,
            (n_cells, grid_red),
            (params.group, params.max_iters, init_step, true),
            None,
            (&bsr_dev, ws),
            counters.pcie_bytes,
        )?;
        // If b_g == 0 on a warm start, reset ws.x to zero so stale guess cannot leak into A x = 0.
        if active_iters == 0
            && params.warm_init
            && ws.host_scalars[0] > ws.host_scalars[2]
        {
            stream
                .memset_zeros(&mut ws.x)
                .map_err(|e| CudaError::Device(format!("dev_pcg zero x: {e:?}")))?;
        }
        self.launch_update_phi0_group(stream, params.group, &ws.x, bufs)?;
        let mat_bytes = match bsr_dev.compact {
            Some(cp) => n_cells * 32 + cp.n_off * 20 + (n_cells + 1) * 4 + n_cells * 4,
            None => nnz_blocks * 36 + (n_cells + 1) * 4,
        };
        let iter_bytes = mat_bytes + n_cells * inv_cell_bytes + ndof * 88;
        let init_vec_bytes = if params.warm_init {
            ndof * 56 + mat_bytes
        } else {
            ndof * 40
        };
        *counters.device_bytes = counters
            .device_bytes
            .saturating_add(init_vec_bytes)
            .saturating_add(active_iters.saturating_mul(iter_bytes));
        Ok(active_iters)
    }

    /// Runs batched GPU PCG iterations with one scalar readback per batch until convergence,
    /// `max_iters`, or breakdown.
    fn run_pcg_batches(
        &self,
        stream: &Arc<CudaStream>,
        (n_cells, grid_red): (usize, u32),
        (group, max_iters, initial_step, double_step): (usize, usize, usize, bool),
        thresh_sq: Option<f64>,
        (bsr_dev, ws): (&DevGroupBsrRef<'_>, &mut GpuGroupPcgWorkspace),
        pcie_bytes: &mut usize,
    ) -> Result<usize, CudaError> {
        Self::reset_pcg_ticket(stream, ws)?;
        let mut batch_start = 0_usize;
        let mut step_len = initial_step;
        let mut active_iters = 0_usize;
        let max_it_f = atome_kernel::cast::usize_to_f64(max_iters);
        while batch_start < max_iters {
            let batch_len = (max_iters - batch_start).min(step_len);
            for _ in 0..batch_len {
                self.launch_pcg_batch_step_inner(
                    stream, n_cells, grid_red, thresh_sq, bsr_dev, ws,
                )?;
            }
            stream
                .memcpy_dtoh(&ws.d_scalars, &mut ws.host_scalars)
                .map_err(|e| CudaError::Device(format!("pcg dtoh scalars: {e:?}")))?;
            *pcie_bytes = pcie_bytes.saturating_add(ws.host_scalars.len() * 8);
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "device iteration counter explicitly clamped into 0..=max_iters"
            )]
            {
                active_iters = ws.host_scalars[6].clamp(0.0, max_it_f).round() as usize;
            }
            let status = ws.host_scalars[7];
            if status < 0.0 || !status.is_finite() {
                return Err(CudaError::NonConverged(format!(
                    "GPU PCG breakdown (group={group}, iter={active_iters}, rr={:.3e}, rz={:.3e}, pap={:.3e})",
                    ws.host_scalars[0], ws.host_scalars[1], ws.host_scalars[3]
                )));
            }
            if status > 0.0 {
                break;
            }
            batch_start += batch_len;
            if double_step {
                step_len = (step_len * 2).min(WARM_PCG_BATCH_CAP);
            }
        }
        Ok(active_iters)
    }

    /// Solves a single-group fixed-source `SP3` `2x2` BSR system `A x = rhs` on GPU.
    /// Returns `(sol, pcg_iters, bytes_moved)`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatch or CUDA driver failure.
    pub fn solve_fixed_source_bsr_gpu(
        &self,
        bsr: &Bsr2x2MatrixF64,
        rhs: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, usize), CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cached = CachedBsrOperator::from_single_bsr(self.lib, &stream, bsr)?;
        let ndof = cached.n_cells * 2;
        if rhs.len() != ndof {
            return Err(CudaError::InvalidInput(
                "fixed-source GPU SP3 RHS length mismatch".to_owned(),
            ));
        }
        let mut ws = GpuGroupPcgWorkspace::new(&stream, ndof)?;
        let mut x = vec![0.0_f64; ndof];
        let mut pcie_bytes = cached.upload_bytes;
        let mut device_bytes = 0_usize;
        let iters = self.solve_within_group_cached_pcg_f64(
            &stream,
            &mut cached,
            &PcgSolveParams {
                group: 0,
                warm_init: false,
                tol,
                max_iters,
            },
            (rhs, &mut x),
            &mut ws,
            &mut PcgByteCounters {
                pcie_bytes: &mut pcie_bytes,
                device_bytes: &mut device_bytes,
            },
        )?;
        Ok((x, iters, pcie_bytes))
    }

    /// Reconstructs all individual fuel/blanket pin powers across `919` assemblies on GPU
    /// (`sp3_reconstruct_pins_f64`), matching CPU [`atome_data::reconstruct_core_pin_powers`].
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatches, `i32` overflow, or launch errors.
    pub fn reconstruct_pins_gpu(
        &self,
        sa_pin_offsets: &[u32],
        sa_powers_w: &[f64],
        pin_form_factors: &[f64],
    ) -> Result<(Vec<f64>, usize), CudaError> {
        let n_sa = sa_powers_w.len();
        let n_pins = pin_form_factors.len();
        let offsets_i32 = validate_reconstruct_pins_inputs(sa_pin_offsets, n_sa, n_pins)?;

        let stream = self.rt.context().default_stream();
        let d_off = stream
            .clone_htod(&offsets_i32)
            .map_err(|e| CudaError::Device(format!("recon htod off: {e:?}")))?;
        let d_sa = stream
            .clone_htod(sa_powers_w)
            .map_err(|e| CudaError::Device(format!("recon htod sa: {e:?}")))?;
        let d_ff = stream
            .clone_htod(pin_form_factors)
            .map_err(|e| CudaError::Device(format!("recon htod ff: {e:?}")))?;
        let mut d_pins = stream
            .alloc_zeros::<f64>(n_pins)
            .map_err(|e| CudaError::Device(format!("recon alloc pins: {e:?}")))?;

        let n_sa_i = i32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("n_sa overflow".to_owned()))?;
        let grid_x = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid n_sa".to_owned()))?;
        crate::launch::CheckedLaunch::new(
            &stream,
            &self.lib.sp3_reconstruct_pins_f64,
            "sp3_reconstruct_pins_f64",
        )?
        .int(&n_sa_i)
        .src_i32(&d_off, n_sa + 1)
        .src_f64(&d_sa, n_sa)
        .src_f64(&d_ff, n_pins)
        .dst_f64(&mut d_pins, n_pins)
        .launch(grid_x, 256)?;
        let pins = stream
            .clone_dtoh(&d_pins)
            .map_err(|e| CudaError::Device(format!("recon dtoh pins: {e:?}")))?;
        let bytes = offsets_i32.len() * 4 + (sa_powers_w.len() + n_pins * 2) * 8;
        Ok((pins, bytes))
    }
}
