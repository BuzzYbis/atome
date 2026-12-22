// SPDX-License-Identifier: MIT

//! Isolated CUDA event microbenchmarks for `SP3` `2x2` BSR `SpMV`, within-group PCG,
//! 33-group scatter assembly, pin reconstruction, and `PCIe` transfers (`--features cuda`).

use atome_data::Bsr2x2MatrixF64;
use atome_neutronics::MultiGroupOperator;

use super::cache::{
    CachedBsrOperator, CachedBsrStorage, GpuSp3SessionCache, PCG_REDUCE_MAX_BLOCKS,
    PrecondPrecision, validate_reconstruct_pins_inputs,
};
use super::pcg::{GpuSp3Solver, PcgByteCounters, PcgSolveParams, ScatterRhsInputs};
use crate::CudaError;

// - functions section                                                                - //

impl GpuSp3Solver<'_> {
    /// Benchmarks isolated `sp3_bsr2x2_spmv_f64` and `sp3_bsr2x2_spmv_and_dot_f64` using CUDA
    /// timing events (`CU_EVENT_DEFAULT`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on BSR validation or CUDA timing failures.
    #[allow(
        clippy::too_many_lines,
        reason = "benchmarks full and compact SP3 SpMV/dot variants under one CUDA timing pass"
    )]
    pub fn bench_spmv_and_dot(
        &self,
        bsr: &Bsr2x2MatrixF64,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<
        (
            crate::gpu_bench::GpuKernelBenchRow,
            crate::gpu_bench::GpuKernelBenchRow,
        ),
        CudaError,
    > {
        bsr.validate("bench_spmv_and_dot")?;
        let n_cells = atome_kernel::cast::u32_to_usize(bsr.n_cells);
        let ndof = n_cells * 2;
        let nnz_blocks = bsr.blocks.len();
        let stream = self.rt.context().default_stream();
        let cached = CachedBsrOperator::from_single_bsr(self.lib, &stream, bsr)?;
        let (d_rp, d_ci, d_vals) = match &cached.storage {
            CachedBsrStorage::AllGroupsResident { d_vals, .. } => {
                (&cached.d_rp, &cached.d_ci, &d_vals[0])
            }
            CachedBsrStorage::StreamingSingleGroup { .. }
            | CachedBsrStorage::SharedBaseFollower => {
                return Err(CudaError::InvalidInput(
                    "unexpected non-resident single-group storage".to_owned(),
                ));
            }
        };
        let x_host = vec![1.0_f64; ndof];
        let d_x = stream
            .clone_htod(&x_host)
            .map_err(|e| CudaError::Device(format!("bench spmv htod x: {e:?}")))?;
        let mut d_y = stream
            .alloc_zeros::<f64>(ndof)
            .map_err(|e| CudaError::Device(format!("bench spmv alloc y: {e:?}")))?;

        let spmv_ms = if let Some(cp) = cached.compact.as_ref() {
            let nc_i = i32::try_from(n_cells)
                .map_err(|_| CudaError::InvalidInput("n_cells".to_owned()))?;
            let vals_len = n_cells * 4 + cp.n_off * 2;
            crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.sp3_compact_spmv_f64,
                    "sp3_compact_spmv_f64",
                )?
                .int(&nc_i)
                .src_i32(&cp.d_off_ptr, n_cells + 1)
                .src_i32(&cp.d_lower_end, n_cells)
                .src_i32(&cp.d_off_cols, cp.n_off)
                .src_f64(d_vals, vals_len)
                .src_f64(&d_x, ndof)
                .dst_f64(&mut d_y, ndof)
                .launch(crate::kernels::checked_grid_1d(n_cells, 256)?, 256)
            })?
        } else {
            crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                self.launch_bsr_spmv(
                    &stream,
                    n_cells,
                    (d_rp, d_ci, d_vals),
                    &d_x,
                    &mut d_y,
                )
            })?
        };
        let max_g = u32::try_from(PCG_REDUCE_MAX_BLOCKS).unwrap_or(512);
        let grid_red = crate::kernels::checked_grid_1d(n_cells, 256)?.clamp(1, max_g);
        let mut d_part = stream
            .alloc_zeros::<f64>(usize::try_from(grid_red).unwrap_or(512))
            .map_err(|e| CudaError::Device(format!("bench spmv alloc part: {e:?}")))?;
        let nc_i = i32::try_from(n_cells)
            .map_err(|_| CudaError::InvalidInput("n_cells".to_owned()))?;
        let gx_u = usize::try_from(grid_red).unwrap_or(0);
        let dot_ms = if let Some(cp) = cached.compact.as_ref() {
            let mut d_scalars = stream
                .alloc_zeros::<f64>(8)
                .map_err(|e| CudaError::Device(format!("bench alloc scalars: {e:?}")))?;
            let mut d_ticket = stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| CudaError::Device(format!("bench alloc ticket: {e:?}")))?;
            let vals_len = n_cells * 4 + cp.n_off * 2;
            crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.sp3_compact_spmv_dot_alpha_f64,
                    "sp3_compact_spmv_dot_alpha_f64",
                )?
                .int(&nc_i)
                .src_i32(&cp.d_off_ptr, n_cells + 1)
                .src_i32(&cp.d_lower_end, n_cells)
                .src_i32(&cp.d_off_cols, cp.n_off)
                .src_f64(d_vals, vals_len)
                .src_f64(&d_x, ndof)
                .dst_f64(&mut d_scalars, 8)
                .dst_f64(&mut d_y, ndof)
                .dst_f64(&mut d_part, gx_u)
                .dst_i32(&mut d_ticket, 1)
                .launch(grid_red, 256)
            })?
        } else {
            crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.sp3_bsr2x2_spmv_and_dot_f64,
                    "sp3_bsr2x2_spmv_and_dot_f64",
                )?
                .int(&nc_i)
                .src_i32(d_rp, n_cells + 1)
                .src_i32(d_ci, nnz_blocks)
                .src_f64(d_vals, nnz_blocks * 4)
                .src_f64(&d_x, ndof)
                .dst_f64(&mut d_y, ndof)
                .dst_f64(&mut d_part, gx_u)
                .launch(grid_red, 256)
            })?
        };
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let spmv_bytes = match cached.compact.as_ref() {
            Some(cp) => {
                n_cells * 32
                    + cp.n_off * 20
                    + (n_cells + 1) * 4
                    + n_cells * 4
                    + n_cells * 32
            }
            None => nnz_blocks * 36 + (n_cells + 1) * 4 + n_cells * 32,
        };
        let dot_bytes = spmv_bytes + n_cells * 16;
        let scale = format!("{n_cells}cells");
        let row_spmv = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "spmv_bsr",
            scale.clone(),
            batch_size,
            &spmv_ms,
            spmv_bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )?;
        let row_dot = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "spmv_dot",
            scale,
            batch_size,
            &dot_ms,
            dot_bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )?;
        Ok((row_spmv, row_dot))
    }

    /// Benchmarks one-group device-resident `solve_within_group_device_pcg_f64` (`pcg_1g`)
    /// with the default `f32` block-Jacobi preconditioner.
    ///
    /// # Errors
    /// Returns [`CudaError`] if operator setup or CUDA timing fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public benchmark API runs isolated within-group device PCG under specified tolerance and iteration cap"
    )]
    pub fn bench_within_group_pcg(
        &self,
        op: &MultiGroupOperator,
        group: usize,
        within_tol: f64,
        max_inner: usize,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let (row, _) = self.bench_within_group_pcg_with_precond(
            op,
            group,
            within_tol,
            max_inner,
            PrecondPrecision::F32,
            spec,
            batch_size,
            warmup,
            iters,
        )?;
        Ok(row)
    }

    /// Benchmarks one-group device-resident `solve_within_group_device_pcg_f64` using the
    /// requested [`PrecondPrecision`] (`f32` or `f64`), returning `(row, mean_pcg_iters)`.
    ///
    /// # Errors
    /// Returns [`CudaError`] if operator setup or CUDA timing fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "public benchmark API runs isolated within-group device PCG with selectable preconditioner precision"
    )]
    pub fn bench_within_group_pcg_with_precond(
        &self,
        op: &MultiGroupOperator,
        group: usize,
        within_tol: f64,
        max_inner: usize,
        precond: PrecondPrecision,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<(crate::gpu_bench::GpuKernelBenchRow, f64), CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cache = GpuSp3SessionCache::new();
        cache.set_precond(precond);
        let _ = cache.prepare_for_multigroup(self.lib, &stream, op, false)?;
        let GpuSp3SessionCache {
            cached,
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut cache;
        let cached = cached.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing cached".to_owned())
        })?;
        let ws = ws
            .as_mut()
            .ok_or_else(|| CudaError::InvalidInput("pcg bench missing ws".to_owned()))?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing dedup".to_owned())
        })?;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("pcg bench missing bufs".to_owned())
        })?;
        let rhs = vec![1.0_f64; op.total_dof()];
        stream
            .memcpy_htod(&rhs, &mut bufs.d_rhs_all)
            .map_err(|e| CudaError::Device(format!("bench pcg htod rhs: {e:?}")))?;
        let mut total_bytes = 0_usize;
        let mut total_iters = 0_usize;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            let mut dummy_pcie = 0_usize;
            let mut dev_bytes = 0_usize;
            let it = self.solve_within_group_device_pcg_f64(
                &stream,
                cached,
                &PcgSolveParams {
                    group,
                    warm_init: false,
                    tol: within_tol,
                    max_iters: max_inner,
                },
                dedup,
                (bufs, ws),
                &mut PcgByteCounters {
                    pcie_bytes: &mut dummy_pcie,
                    device_bytes: &mut dev_bytes,
                },
            )?;
            total_bytes = total_bytes.saturating_add(dev_bytes);
            total_iters = total_iters.saturating_add(it);
            Ok(())
        })?;
        let runs = (warmup + iters).max(1);
        let bytes_per_iter = total_bytes / runs;
        let mean_iters = atome_kernel::cast::usize_to_f64(total_iters)
            / atome_kernel::cast::usize_to_f64(runs);
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let label = match precond {
            PrecondPrecision::F32 => "pcg_1g",
            PrecondPrecision::F64 => "pcg_1g_f64",
        };
        let row = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            label,
            format!("{}cells_g{}", op.n_cells, group),
            batch_size,
            &ms,
            bytes_per_iter,
            spec,
            vram,
            ">=50% peak",
            None,
        )?;
        Ok((row, mean_iters))
    }

    /// Benchmarks `launch_group_scatter_rhs` swept across all `op.n_groups` energy groups (`scatter_33g`).
    ///
    /// # Errors
    /// Returns [`CudaError`] if operator setup or CUDA timing fails.
    pub fn bench_scatter_33g(
        &self,
        op: &MultiGroupOperator,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let stream = self.rt.context().default_stream();
        let mut cache = GpuSp3SessionCache::new();
        let _ = cache.prepare_for_multigroup(self.lib, &stream, op, false)?;
        let GpuSp3SessionCache {
            ws,
            dedup,
            cmfd_bufs,
            ..
        } = &mut cache;
        let ws = ws.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing ws".to_owned())
        })?;
        let dedup = dedup.as_ref().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing dedup".to_owned())
        })?;
        let bufs = cmfd_bufs.as_mut().ok_or_else(|| {
            CudaError::InvalidInput("scatter bench missing bufs".to_owned())
        })?;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            for g in 0..op.n_groups {
                self.launch_group_scatter_rhs(
                    &stream,
                    &ScatterRhsInputs {
                        n_cells: op.n_cells,
                        n_groups: op.n_groups,
                        group: g,
                        d_rhs_all: &bufs.d_rhs_all,
                        dedup,
                        d_phi0_cell: &bufs.d_phi0_cell,
                    },
                    &mut ws.b,
                )?;
            }
            Ok(())
        })?;
        let bytes_per_iter = op.n_groups * op.n_cells * (8 + 8 + 16);
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "scatter_33g",
            format!("{}x{}G", op.n_cells, op.n_groups),
            batch_size,
            &ms,
            bytes_per_iter,
            spec,
            vram,
            "zero-sync",
            None,
        )
    }

    /// Benchmarks `sp3_reconstruct_pins_f64` across `n_pins` core fuel/blanket pins (`pin_recon`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on overflow or CUDA timing failures.
    pub fn bench_pin_recon(
        &self,
        sa_pin_offsets: &[u32],
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let n_sa = sa_pin_offsets.len().saturating_sub(1);
        let n_pins = usize::try_from(*sa_pin_offsets.last().unwrap_or(&0))
            .map_err(|_| CudaError::InvalidInput("n_pins overflow".to_owned()))?;
        let offsets_i32 = validate_reconstruct_pins_inputs(sa_pin_offsets, n_sa, n_pins)?;
        let stream = self.rt.context().default_stream();
        let d_off = stream
            .clone_htod(&offsets_i32)
            .map_err(|e| CudaError::Device(format!("bench recon htod off: {e:?}")))?;
        let d_sa = stream
            .clone_htod(&vec![8.4e6_f64; n_sa])
            .map_err(|e| CudaError::Device(format!("bench recon htod sa: {e:?}")))?;
        let d_ff = stream
            .clone_htod(&vec![1.0_f64; n_pins])
            .map_err(|e| CudaError::Device(format!("bench recon htod ff: {e:?}")))?;
        let mut d_pins = stream
            .alloc_zeros::<f64>(n_pins)
            .map_err(|e| CudaError::Device(format!("bench recon alloc pins: {e:?}")))?;
        let n_sa_i = i32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("n_sa".to_owned()))?;
        let grid_x = u32::try_from(n_sa)
            .map_err(|_| CudaError::InvalidInput("grid_x".to_owned()))?;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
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
            .launch(grid_x, 256)
        })?;
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let bytes = offsets_i32.len() * 4 + (n_sa + n_pins * 2) * 8;
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pin_recon",
            format!("{n_pins}pins"),
            batch_size,
            &ms,
            bytes,
            spec,
            vram,
            ">=65% peak",
            None,
        )
    }

    /// Benchmarks H2D and D2H `PCIe` transfer rates across `n_f64` doubles (default `116.5 MiB`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on allocation or CUDA timing failure.
    pub fn bench_pcie_transfer(
        &self,
        n_f64: usize,
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<
        (
            crate::gpu_bench::GpuKernelBenchRow,
            crate::gpu_bench::GpuKernelBenchRow,
        ),
        CudaError,
    > {
        let stream = self.rt.context().default_stream();
        let host = vec![1.0_f64; n_f64];
        let mut host_out = vec![0.0_f64; n_f64];
        let mut dev = stream
            .alloc_zeros::<f64>(n_f64)
            .map_err(|e| CudaError::Device(format!("bench pcie alloc: {e:?}")))?;
        let h2d_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            stream
                .memcpy_htod(&host, &mut dev)
                .map_err(|e| CudaError::Device(format!("bench h2d: {e:?}")))
        })?;
        let d2h_ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            stream
                .memcpy_dtoh(&dev, &mut host_out)
                .map_err(|e| CudaError::Device(format!("bench d2h: {e:?}")))
        })?;
        let bytes = n_f64 * 8;
        let mib = atome_kernel::cast::usize_to_f64(bytes) / (1024.0 * 1024.0);
        let scale = format!("{mib:.1}MiB");
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        let r_h2d = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pcie_h2d",
            scale.clone(),
            batch_size,
            &h2d_ms,
            bytes,
            spec,
            vram,
            "zero per-iter",
            None,
        )?;
        let r_d2h = crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "pcie_d2h",
            scale,
            batch_size,
            &d2h_ms,
            bytes,
            spec,
            vram,
            "zero per-iter",
            None,
        )?;
        Ok((r_h2d, r_d2h))
    }
}
