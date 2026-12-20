// SPDX-License-Identifier: MIT

//! Chunked GPU `CRAM-16` `IPF` depletion driver keeping complex scratch workspaces strictly
//! within the `<= 300 MiB` VRAM cap (`<= 2,048` burnup zones per launch).

use crate::CudaError;

// - constants section                                                                - //

/// Maximum per-chunk complex matrix workspace allowed on GPU (`300 MiB`).
pub const MAX_CRAM_WORKSPACE_BYTES: usize = 300 * 1024 * 1024;
/// Maximum independent burnup zones solved concurrently per CUDA launch (`<= 2,048`).
pub const MAX_CRAM_ZONES_PER_CHUNK: usize = 2_048;

// - functions section                                                                - //

/// Computes the exact number of burnup zones per chunk satisfying both `<= 2,048` zones and
/// `chunk * n_rows^2 * 16 bytes <= 300 MiB`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `n_rows == 0` or a single `n_rows x n_rows` complex
/// matrix already exceeds `MAX_CRAM_WORKSPACE_BYTES`.
pub fn cram_chunk_zones(n_rows: usize, n_zones: usize) -> Result<usize, CudaError> {
    if n_rows == 0 {
        return Err(CudaError::InvalidInput(
            "cram_chunk_zones requires n_rows >= 1".to_owned(),
        ));
    }
    if n_zones == 0 {
        return Ok(0);
    }
    let per_zone_bytes = n_rows
        .checked_mul(n_rows)
        .and_then(|nn| nn.checked_mul(16))
        .ok_or_else(|| {
            CudaError::InvalidInput("CRAM workspace size overflow".to_owned())
        })?;
    let max_by_mem = MAX_CRAM_WORKSPACE_BYTES / per_zone_bytes;
    if max_by_mem == 0 {
        return Err(CudaError::InvalidInput(format!(
            "single zone n_rows={n_rows} ({per_zone_bytes} bytes) exceeds 300 MiB CRAM workspace limit"
        )));
    }
    Ok(n_zones.min(MAX_CRAM_ZONES_PER_CHUNK).min(max_by_mem))
}

// - structures section                                                               - //

/// GPU batched `CRAM-16` solver result across all requested burnup zones.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuCramBatchResult {
    /// Final nuclide densities per zone (`len == n_zones`, each `len == n_rows`).
    pub n_final_zones: Vec<Vec<f64>>,
    /// Maximum relative closed-chain atom conservation error across all zones.
    pub max_atom_err: f64,
    /// Number of GPU kernel launch chunks executed.
    pub chunks_executed: usize,
    /// Bytes processed across GPU inputs/outputs (for GDDR7 bandwidth reporting).
    pub bytes_moved: usize,
}

/// Live `cudarc` driver executing chunked batched `CRAM-16` (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuCram16Engine<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

#[cfg(feature = "cuda")]
impl<'a> GpuCram16Engine<'a> {
    // constructors
    /// Creates a GPU batched `CRAM-16` engine bound to the active CUDA runtime and kernel library.
    #[must_use]
    pub fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    // functions
    /// Executes batched `CRAM-16` `IPF` on shared-sparsity `n_zones` matrices in chunks fitting
    /// `<= 300 MiB` (`<= 2,048` zones/chunk).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on dimension/index mismatches or CUDA driver/launch errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared-topology batched CRAM-16 takes CSR pattern, per-zone values, steps, and inventories"
    )]
    pub fn deplete_batched_shared_csr(
        &self,
        n_rows: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        zone_values: &[&[f64]],
        dt_s: &[f64],
        n_init: &[&[f64]],
        m_sub: usize,
        clamp_negative: bool,
    ) -> Result<GpuCramBatchResult, CudaError> {
        let n_zones = zone_values.len();
        if n_zones == 0 {
            return Ok(GpuCramBatchResult {
                n_final_zones: Vec::new(),
                max_atom_err: 0.0,
                chunks_executed: 0,
                bytes_moved: 0,
            });
        }
        let nnz = col_idx.len();
        if row_ptr.len() != n_rows + 1
            || dt_s.len() != n_zones
            || n_init.len() != n_zones
            || zone_values.iter().any(|v| v.len() != nnz)
            || n_init.iter().any(|v| v.len() != n_rows)
        {
            return Err(CudaError::InvalidInput(
                "batched CRAM-16 input slice lengths mismatch".to_owned(),
            ));
        }

        let chunk_max = cram_chunk_zones(n_rows, n_zones)?;
        let stream = self.rt.context().default_stream();
        let d_row_ptr = stream
            .clone_htod(row_ptr)
            .map_err(|e| CudaError::InvalidInput(format!("cram htod row_ptr: {e:?}")))?;
        let d_col_idx = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::InvalidInput(format!("cram htod col_idx: {e:?}")))?;

        // Separate real and imaginary dense `n_rows x n_rows` workspaces (16 bytes/entry total).
        let mat_stride = n_rows * n_rows;
        let mut d_work_re = stream
            .alloc_zeros::<f64>(chunk_max * mat_stride)
            .map_err(|e| CudaError::InvalidInput(format!("cram alloc work_re: {e:?}")))?;
        let mut d_work_im = stream
            .alloc_zeros::<f64>(chunk_max * mat_stride)
            .map_err(|e| CudaError::InvalidInput(format!("cram alloc work_im: {e:?}")))?;
        let mut d_rhs_re = stream
            .alloc_zeros::<f64>(chunk_max * n_rows)
            .map_err(|e| CudaError::InvalidInput(format!("cram alloc rhs_re: {e:?}")))?;
        let mut d_rhs_im = stream
            .alloc_zeros::<f64>(chunk_max * n_rows)
            .map_err(|e| CudaError::InvalidInput(format!("cram alloc rhs_im: {e:?}")))?;

        let mut out_zones = Vec::with_capacity(n_zones);
        let mut max_atom_err = 0.0_f64;
        let mut chunks_executed = 0_usize;
        let mut bytes_moved = (row_ptr.len() + col_idx.len()) * 4;

        let mut start = 0_usize;
        while start < n_zones {
            let count = (n_zones - start).min(chunk_max);
            let moved = self.launch_cram_chunk(
                &stream,
                n_rows,
                nnz,
                m_sub,
                clamp_negative,
                (&d_row_ptr, &d_col_idx),
                (&mut d_work_re, &mut d_work_im, &mut d_rhs_re, &mut d_rhs_im),
                (
                    &zone_values[start..start + count],
                    &dt_s[start..start + count],
                    &n_init[start..start + count],
                ),
                (&mut out_zones, &mut max_atom_err),
            )?;
            bytes_moved = bytes_moved.saturating_add(moved);
            chunks_executed += 1;
            start += count;
        }

        Ok(GpuCramBatchResult {
            n_final_zones: out_zones,
            max_atom_err,
            chunks_executed,
            bytes_moved,
        })
    }

    /// Packs, uploads, launches, and downloads one `<= 300 MiB` chunk of `CRAM-16` `IPF` zones,
    /// reusing the caller's complex scratch buffers (`d_work_re`, `d_work_im`, `d_rhs_re`,
    /// `d_rhs_im`) and returning the chunk's `PCIe` byte count.
    #[allow(
        clippy::too_many_arguments,
        reason = "executes one <=300 MiB GPU CRAM-16 IPF chunk"
    )]
    fn launch_cram_chunk(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n_rows: usize,
        nnz: usize,
        m_sub: usize,
        clamp_negative: bool,
        csr_dev: (
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<i32>,
        ),
        work_dev: (
            &mut cudarc::driver::CudaSlice<f64>,
            &mut cudarc::driver::CudaSlice<f64>,
            &mut cudarc::driver::CudaSlice<f64>,
            &mut cudarc::driver::CudaSlice<f64>,
        ),
        host_slice: (&[&[f64]], &[f64], &[&[f64]]),
        accum_out: (&mut Vec<Vec<f64>>, &mut f64),
    ) -> Result<usize, CudaError> {
        let (d_row_ptr, d_col_idx) = csr_dev;
        let (d_work_re, d_work_im, d_rhs_re, d_rhs_im) = work_dev;
        let (zone_vals, dt_s, n_init) = host_slice;
        let (out_zones, max_atom_err) = accum_out;
        let count = zone_vals.len();

        let (count_i32, n_rows_i32, nnz_i32, m_sub_i32) = (
            i32::try_from(count).map_err(|_| {
                CudaError::InvalidInput("chunk count overflow".to_owned())
            })?,
            i32::try_from(n_rows)
                .map_err(|_| CudaError::InvalidInput("n_rows overflow".to_owned()))?,
            i32::try_from(nnz)
                .map_err(|_| CudaError::InvalidInput("nnz overflow".to_owned()))?,
            i32::try_from(m_sub)
                .map_err(|_| CudaError::InvalidInput("m_sub overflow".to_owned()))?,
        );
        let clamp_i32 = i32::from(clamp_negative);

        let mut vals_flat = Vec::with_capacity(count * nnz);
        let mut init_flat = Vec::with_capacity(count * n_rows);
        for z in 0..count {
            vals_flat.extend_from_slice(zone_vals[z]);
            init_flat.extend_from_slice(n_init[z]);
        }
        let d_vals = stream
            .clone_htod(&vals_flat)
            .map_err(|e| CudaError::InvalidInput(format!("cram htod vals: {e:?}")))?;
        let d_dt = stream
            .clone_htod(dt_s)
            .map_err(|e| CudaError::InvalidInput(format!("cram htod dt: {e:?}")))?;
        let d_init = stream
            .clone_htod(&init_flat)
            .map_err(|e| CudaError::InvalidInput(format!("cram htod init: {e:?}")))?;
        let mut d_out = stream
            .alloc_zeros::<f64>(count * n_rows)
            .map_err(|e| CudaError::InvalidInput(format!("cram alloc out: {e:?}")))?;

        let block_x = 128_u32;
        let grid_x = crate::kernels::checked_grid_1d(count, block_x)?;
        let mat_stride = n_rows * n_rows;
        crate::launch::CheckedLaunch::new(
            stream,
            &self.lib.cram16_batched_ipf_f64,
            "cram16_batched_ipf_f64",
        )?
        .int(&count_i32)
        .int(&n_rows_i32)
        .int(&nnz_i32)
        .src_i32(d_row_ptr, n_rows + 1)
        .src_i32(d_col_idx, nnz)
        .src_f64(&d_vals, count * nnz)
        .src_f64(&d_dt, count)
        .int(&m_sub_i32)
        .int(&clamp_i32)
        .src_f64(&d_init, count * n_rows)
        .dst_f64(&mut d_out, count * n_rows)
        .dst_f64(d_work_re, count * mat_stride)
        .dst_f64(d_work_im, count * mat_stride)
        .dst_f64(d_rhs_re, count * n_rows)
        .dst_f64(d_rhs_im, count * n_rows)
        .launch(grid_x, block_x)?;
        let out_flat = stream
            .clone_dtoh(&d_out)
            .map_err(|e| CudaError::InvalidInput(format!("cram dtoh out: {e:?}")))?;
        for (local, &init_vec) in n_init.iter().enumerate() {
            let s = local * n_rows;
            let vec_out = out_flat[s..s + n_rows].to_vec();
            let sum0: f64 = init_vec.iter().sum();
            let sum1: f64 = vec_out.iter().sum();
            let err = (sum1 - sum0).abs() / sum0.abs().max(1.0e-30);
            *max_atom_err = (*max_atom_err).max(err);
            out_zones.push(vec_out);
        }
        // Account for matrix values (8 B), initial + final inventories (16 B), and `dt` (8 B).
        Ok(vals_flat.len() * 8 + init_flat.len() * 16 + count * 8)
    }

    /// Benchmarks GPU `cram16_batched_ipf_f64` kernel execution time via `CU_EVENT_DEFAULT`
    /// excluding repeated host packing.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on length mismatches or CUDA timing errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "times isolated CRAM-16 batched kernel launches with configurable batch_size, warmup, and iters"
    )]
    pub fn bench_batched_kernel_only(
        &self,
        n_rows: usize,
        row_ptr: &[i32],
        col_idx: &[i32],
        zone_values: &[&[f64]],
        dt_s: &[f64],
        n_init: &[&[f64]],
        spec: &crate::gpu_bench::GpuPeakSpec,
        batch_size: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<crate::gpu_bench::GpuKernelBenchRow, CudaError> {
        let n_zones = zone_values.len();
        let nnz = col_idx.len();
        if n_zones == 0
            || row_ptr.len() != n_rows + 1
            || dt_s.len() != n_zones
            || n_init.len() != n_zones
            || zone_values.iter().any(|v| v.len() != nnz)
            || n_init.iter().any(|v| v.len() != n_rows)
        {
            return Err(CudaError::InvalidInput(
                "bench_batched_kernel_only input mismatch".to_owned(),
            ));
        }
        let count = cram_chunk_zones(n_rows, n_zones)?;
        let chunks = n_zones.div_ceil(count);
        let stream = self.rt.context().default_stream();
        let d_rp = stream
            .clone_htod(row_ptr)
            .map_err(|e| CudaError::InvalidInput(format!("bench cram htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::InvalidInput(format!("bench cram htod ci: {e:?}")))?;
        let mut vals_flat = Vec::with_capacity(count * nnz);
        let mut init_flat = Vec::with_capacity(count * n_rows);
        for z in 0..count {
            vals_flat.extend_from_slice(zone_values[z]);
            init_flat.extend_from_slice(n_init[z]);
        }
        let d_vals = stream.clone_htod(&vals_flat).map_err(|e| {
            CudaError::InvalidInput(format!("bench cram htod vals: {e:?}"))
        })?;
        let d_dt = stream
            .clone_htod(&dt_s[..count])
            .map_err(|e| CudaError::InvalidInput(format!("bench cram htod dt: {e:?}")))?;
        let d_init = stream.clone_htod(&init_flat).map_err(|e| {
            CudaError::InvalidInput(format!("bench cram htod init: {e:?}"))
        })?;
        let mut d_out = stream.alloc_zeros::<f64>(count * n_rows).map_err(|e| {
            CudaError::InvalidInput(format!("bench cram alloc out: {e:?}"))
        })?;
        let mat_stride = n_rows * n_rows;
        let mut d_work_re =
            stream.alloc_zeros::<f64>(count * mat_stride).map_err(|e| {
                CudaError::InvalidInput(format!("bench cram alloc wre: {e:?}"))
            })?;
        let mut d_work_im =
            stream.alloc_zeros::<f64>(count * mat_stride).map_err(|e| {
                CudaError::InvalidInput(format!("bench cram alloc wim: {e:?}"))
            })?;
        let mut d_rhs_re = stream.alloc_zeros::<f64>(count * n_rows).map_err(|e| {
            CudaError::InvalidInput(format!("bench cram alloc rre: {e:?}"))
        })?;
        let mut d_rhs_im = stream.alloc_zeros::<f64>(count * n_rows).map_err(|e| {
            CudaError::InvalidInput(format!("bench cram alloc rim: {e:?}"))
        })?;
        let (count_i32, n_rows_i32, nnz_i32, m_sub_i32) = (
            i32::try_from(count)
                .map_err(|_| CudaError::InvalidInput("count".to_owned()))?,
            i32::try_from(n_rows)
                .map_err(|_| CudaError::InvalidInput("n_rows".to_owned()))?,
            i32::try_from(nnz).map_err(|_| CudaError::InvalidInput("nnz".to_owned()))?,
            1_i32,
        );
        let clamp_i32 = 1_i32;
        let grid_x = crate::kernels::checked_grid_1d(count, 128)?;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            for _ in 0..chunks {
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.cram16_batched_ipf_f64,
                    "cram16_batched_ipf_f64",
                )?
                .int(&count_i32)
                .int(&n_rows_i32)
                .int(&nnz_i32)
                .src_i32(&d_rp, n_rows + 1)
                .src_i32(&d_ci, nnz)
                .src_f64(&d_vals, count * nnz)
                .src_f64(&d_dt, count)
                .int(&m_sub_i32)
                .int(&clamp_i32)
                .src_f64(&d_init, count * n_rows)
                .dst_f64(&mut d_out, count * n_rows)
                .dst_f64(&mut d_work_re, count * mat_stride)
                .dst_f64(&mut d_work_im, count * mat_stride)
                .dst_f64(&mut d_rhs_re, count * n_rows)
                .dst_f64(&mut d_rhs_im, count * n_rows)
                .launch(grid_x, 128)?;
            }
            Ok(())
        })?;
        let bytes = chunks
            * (vals_flat.len() * 8 + init_flat.len() * 16 + count * mat_stride * 16);
        let vram = crate::gpu_bench::sample_used_vram_mib(self.rt);
        crate::gpu_bench::GpuKernelBenchRow::from_samples(
            "cram16",
            format!("{n_zones}z_{n_rows}n"),
            batch_size,
            &ms,
            bytes,
            spec,
            vram,
            "<=300MiB ws",
            None,
        )
    }
}
