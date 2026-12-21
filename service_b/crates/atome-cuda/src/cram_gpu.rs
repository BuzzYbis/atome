// SPDX-License-Identifier: MIT

//! Chunked GPU `CRAM-16` `IPF` depletion driver keeping complex scratch workspaces strictly
//! within the `<= 300 MiB` VRAM cap (`<= 2,048` burnup zones per launch).

use crate::CudaError;
use atome_kernel::launch::{checked_extent2, i32_count};
use atome_kernel::subchannel::validate_pin_subchannel_map_i32;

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

/// Validates Bateman CSR sparsity indices (`C29`) and substep count `m_sub >= 1` before any GPU
/// `CRAM-16` upload or launch, preventing out-of-bounds global matrix writes on the device.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `n_rows == 0`, `m_sub == 0`, counts overflow `i32`, or
/// `(row_ptr, col_idx)` fails Creusot-verified CSR bounds checks.
pub fn validate_cram_csr_inputs(
    n_rows: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
    m_sub: usize,
) -> Result<(), CudaError> {
    if n_rows == 0 {
        return Err(CudaError::InvalidInput(
            "CRAM-16 requires n_rows >= 1".to_owned(),
        ));
    }
    if m_sub == 0 {
        return Err(CudaError::InvalidInput(
            "CRAM-16 requires m_sub >= 1".to_owned(),
        ));
    }
    if i32_count(n_rows).is_none()
        || i32_count(col_idx.len()).is_none()
        || i32_count(m_sub).is_none()
    {
        return Err(CudaError::InvalidInput(
            "CRAM-16 dimension or substep count exceeds kernel int".to_owned(),
        ));
    }
    if !validate_pin_subchannel_map_i32(n_rows, n_rows, row_ptr, col_idx) {
        return Err(CudaError::InvalidInput(
            "CRAM-16 CSR (row_ptr, col_idx) failed C29 bounds validation".to_owned(),
        ));
    }
    Ok(())
}

/// Unpacks flattened CRAM-16 zone outputs, rejecting any non-finite (`NaN`/`Inf`) entries
/// (such as singular complex LU pivots) instead of silently masking them via `f64::max`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on slice length mismatch or [`CudaError::NonConverged`]
/// if any zone output contains a non-finite value.
pub fn unpack_and_check_cram_chunk(
    n_rows: usize,
    n_init: &[&[f64]],
    out_flat: &[f64],
    out_zones: &mut Vec<Vec<f64>>,
    max_atom_err: &mut f64,
) -> Result<(), CudaError> {
    let expected = checked_extent2(n_init.len(), n_rows).ok_or_else(|| {
        CudaError::InvalidInput("CRAM-16 output extent overflow".to_owned())
    })?;
    if out_flat.len() < expected {
        return Err(CudaError::InvalidInput(format!(
            "CRAM-16 output slice len {} < expected {expected}",
            out_flat.len()
        )));
    }
    for (local, &init_vec) in n_init.iter().enumerate() {
        let s = local * n_rows;
        let slice = &out_flat[s..s + n_rows];
        if let Some((row, &bad)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite())
        {
            return Err(CudaError::NonConverged(format!(
                "GPU CRAM-16 produced non-finite value ({bad}) at zone {local}, nuclide {row} (singular complex LU pivot or stiff overflow)"
            )));
        }
        let sum0: f64 = init_vec.iter().sum();
        let sum1: f64 = slice.iter().sum();
        let err = (sum1 - sum0).abs() / sum0.abs().max(1.0e-30);
        if !err.is_finite() {
            return Err(CudaError::NonConverged(format!(
                "GPU CRAM-16 atom conservation error non-finite at zone {local}"
            )));
        }
        *max_atom_err = (*max_atom_err).max(err);
        out_zones.push(slice.to_vec());
    }
    Ok(())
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

/// Reusable per-chunk device buffers avoiding repeated device allocations across chunks.
#[cfg(feature = "cuda")]
struct CramChunkBuffers {
    vals: cudarc::driver::CudaSlice<f64>,
    dt: cudarc::driver::CudaSlice<f64>,
    init: cudarc::driver::CudaSlice<f64>,
    out: cudarc::driver::CudaSlice<f64>,
    work_re: cudarc::driver::CudaSlice<f64>,
    work_im: cudarc::driver::CudaSlice<f64>,
    rhs_re: cudarc::driver::CudaSlice<f64>,
    rhs_im: cudarc::driver::CudaSlice<f64>,
}

#[cfg(feature = "cuda")]
impl CramChunkBuffers {
    // constructors
    /// Allocates reusable device buffers sized for up to `chunk_max` zones.
    fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        chunk_max: usize,
        n_rows: usize,
        nnz: usize,
    ) -> Result<Self, CudaError> {
        let alloc = |len: usize, tag: &str| {
            stream
                .alloc_zeros::<f64>(len.max(1))
                .map_err(|e| CudaError::Device(format!("cram alloc {tag}: {e:?}")))
        };
        let mat_stride = checked_extent2(n_rows, n_rows)
            .ok_or_else(|| CudaError::InvalidInput("cram mat_stride overflow".into()))?;
        let work_len = checked_extent2(chunk_max, mat_stride)
            .ok_or_else(|| CudaError::InvalidInput("cram work len overflow".into()))?;
        let vec_len = checked_extent2(chunk_max, n_rows)
            .ok_or_else(|| CudaError::InvalidInput("cram vec len overflow".into()))?;
        let vals_len = checked_extent2(chunk_max, nnz)
            .ok_or_else(|| CudaError::InvalidInput("cram vals len overflow".into()))?;
        Ok(Self {
            vals: alloc(vals_len, "vals")?,
            dt: alloc(chunk_max, "dt")?,
            init: alloc(vec_len, "init")?,
            out: alloc(vec_len, "out")?,
            work_re: alloc(work_len, "work_re")?,
            work_im: alloc(work_len, "work_im")?,
            rhs_re: alloc(vec_len, "rhs_re")?,
            rhs_im: alloc(vec_len, "rhs_im")?,
        })
    }
}

/// Chunk geometry and integration flags for [`GpuCram16Engine::launch_cram_chunk`].
#[cfg(feature = "cuda")]
struct CramChunkSpec {
    n_rows: usize,
    nnz: usize,
    m_sub: usize,
    clamp_negative: bool,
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
    /// Returns [`CudaError::InvalidInput`] on dimension/CSR validation failure,
    /// [`CudaError::NonConverged`] on singular complex pivots, or [`CudaError::Device`] on CUDA
    /// driver/launch failures.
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
        validate_cram_csr_inputs(n_rows, row_ptr, col_idx, m_sub)?;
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
        if dt_s.len() != n_zones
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
            .map_err(|e| CudaError::Device(format!("cram htod row_ptr: {e:?}")))?;
        let d_col_idx = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::Device(format!("cram htod col_idx: {e:?}")))?;
        let mut bufs = CramChunkBuffers::new(&stream, chunk_max, n_rows, nnz)?;
        let mut vals_flat = Vec::with_capacity(chunk_max * nnz);
        let mut init_flat = Vec::with_capacity(chunk_max * n_rows);
        let mut out_flat = vec![0.0_f64; chunk_max * n_rows];

        let mut out_zones = Vec::with_capacity(n_zones);
        let mut max_atom_err = 0.0_f64;
        let mut chunks_executed = 0_usize;
        let mut bytes_moved = (row_ptr.len() + col_idx.len()) * 4;

        let spec = CramChunkSpec {
            n_rows,
            nnz,
            m_sub,
            clamp_negative,
        };
        let mut start = 0_usize;
        while start < n_zones {
            let count = (n_zones - start).min(chunk_max);
            let moved = self.launch_cram_chunk(
                &stream,
                &spec,
                (&d_row_ptr, &d_col_idx, &mut bufs),
                (&mut vals_flat, &mut init_flat, &mut out_flat),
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
    /// reusing pre-allocated device and host staging buffers.
    fn launch_cram_chunk(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        spec: &CramChunkSpec,
        (d_row_ptr, d_col_idx, bufs): (
            &cudarc::driver::CudaSlice<i32>,
            &cudarc::driver::CudaSlice<i32>,
            &mut CramChunkBuffers,
        ),
        host_scratch: (&mut Vec<f64>, &mut Vec<f64>, &mut [f64]),
        host_slice: (&[&[f64]], &[f64], &[&[f64]]),
        accum_out: (&mut Vec<Vec<f64>>, &mut f64),
    ) -> Result<usize, CudaError> {
        let CramChunkSpec {
            n_rows,
            nnz,
            m_sub,
            clamp_negative,
        } = *spec;
        let (vals_flat, init_flat, out_flat) = host_scratch;
        let (zone_vals, dt_s, n_init) = host_slice;
        let (out_zones, max_atom_err) = accum_out;
        let count = zone_vals.len();

        let (count_i32, n_rows_i32, nnz_i32, m_sub_i32) = (
            i32_count(count).ok_or_else(|| {
                CudaError::InvalidInput("chunk count overflow".to_owned())
            })?,
            i32_count(n_rows)
                .ok_or_else(|| CudaError::InvalidInput("n_rows overflow".to_owned()))?,
            i32_count(nnz)
                .ok_or_else(|| CudaError::InvalidInput("nnz overflow".to_owned()))?,
            i32_count(m_sub)
                .ok_or_else(|| CudaError::InvalidInput("m_sub overflow".to_owned()))?,
        );
        let clamp_i32 = i32::from(clamp_negative);

        vals_flat.clear();
        init_flat.clear();
        for z in 0..count {
            vals_flat.extend_from_slice(zone_vals[z]);
            init_flat.extend_from_slice(n_init[z]);
        }
        let vals_len = count * nnz;
        let vec_len = count * n_rows;
        if vals_len > 0 {
            stream
                .memcpy_htod(vals_flat, &mut bufs.vals.slice_mut(..vals_len))
                .map_err(|e| CudaError::Device(format!("cram htod vals: {e:?}")))?;
        }
        stream
            .memcpy_htod(dt_s, &mut bufs.dt.slice_mut(..count))
            .map_err(|e| CudaError::Device(format!("cram htod dt: {e:?}")))?;
        stream
            .memcpy_htod(init_flat, &mut bufs.init.slice_mut(..vec_len))
            .map_err(|e| CudaError::Device(format!("cram htod init: {e:?}")))?;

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
        .src_f64(&bufs.vals, vals_len)
        .src_f64(&bufs.dt, count)
        .int(&m_sub_i32)
        .int(&clamp_i32)
        .src_f64(&bufs.init, vec_len)
        .dst_f64(&mut bufs.out, vec_len)
        .dst_f64(&mut bufs.work_re, count * mat_stride)
        .dst_f64(&mut bufs.work_im, count * mat_stride)
        .dst_f64(&mut bufs.rhs_re, vec_len)
        .dst_f64(&mut bufs.rhs_im, vec_len)
        .launch(grid_x, block_x)?;
        stream
            .memcpy_dtoh(&bufs.out.slice(..vec_len), &mut out_flat[..vec_len])
            .map_err(|e| CudaError::Device(format!("cram dtoh out: {e:?}")))?;
        unpack_and_check_cram_chunk(
            n_rows,
            n_init,
            &out_flat[..vec_len],
            out_zones,
            max_atom_err,
        )?;
        Ok(vals_flat.len() * 8 + init_flat.len() * 16 + count * 8)
    }

    /// Benchmarks GPU `cram16_batched_ipf_f64` kernel execution time via `CU_EVENT_DEFAULT`
    /// excluding repeated host packing.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on validation mismatches or [`CudaError::Device`] on
    /// CUDA timing errors.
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
        validate_cram_csr_inputs(n_rows, row_ptr, col_idx, 1)?;
        let n_zones = zone_values.len();
        let nnz = col_idx.len();
        if n_zones == 0
            || dt_s.len() != n_zones
            || n_init.len() != n_zones
            || zone_values.iter().any(|v| v.len() != nnz)
            || n_init.iter().any(|v| v.len() != n_rows)
        {
            return Err(CudaError::InvalidInput(
                "bench_batched_kernel_only input mismatch".to_owned(),
            ));
        }
        let chunk_max = cram_chunk_zones(n_rows, n_zones)?;
        let stream = self.rt.context().default_stream();
        let d_rp = stream
            .clone_htod(row_ptr)
            .map_err(|e| CudaError::Device(format!("bench cram htod rp: {e:?}")))?;
        let d_ci = stream
            .clone_htod(col_idx)
            .map_err(|e| CudaError::Device(format!("bench cram htod ci: {e:?}")))?;
        let mut bufs = CramChunkBuffers::new(&stream, chunk_max, n_rows, nnz)?;
        let mut vals_flat = Vec::with_capacity(chunk_max * nnz);
        let mut init_flat = Vec::with_capacity(chunk_max * n_rows);
        for z in 0..chunk_max {
            vals_flat.extend_from_slice(zone_values[z]);
            init_flat.extend_from_slice(n_init[z]);
        }
        if !vals_flat.is_empty() {
            stream
                .memcpy_htod(&vals_flat, &mut bufs.vals.slice_mut(..vals_flat.len()))
                .map_err(|e| CudaError::Device(format!("bench cram htod vals: {e:?}")))?;
        }
        stream
            .memcpy_htod(&dt_s[..chunk_max], &mut bufs.dt.slice_mut(..chunk_max))
            .map_err(|e| CudaError::Device(format!("bench cram htod dt: {e:?}")))?;
        stream
            .memcpy_htod(&init_flat, &mut bufs.init.slice_mut(..init_flat.len()))
            .map_err(|e| CudaError::Device(format!("bench cram htod init: {e:?}")))?;

        let (n_rows_i32, nnz_i32, m_sub_i32, clamp_i32) = (
            i32_count(n_rows).ok_or_else(|| CudaError::InvalidInput("n_rows".into()))?,
            i32_count(nnz).ok_or_else(|| CudaError::InvalidInput("nnz".into()))?,
            1_i32,
            1_i32,
        );
        let mat_stride = n_rows * n_rows;
        let ms = crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
            let mut rem = n_zones;
            while rem > 0 {
                let c = rem.min(chunk_max);
                let c_i32 = i32_count(c)
                    .ok_or_else(|| CudaError::InvalidInput("chunk count".into()))?;
                let grid_x = crate::kernels::checked_grid_1d(c, 128)?;
                crate::launch::CheckedLaunch::new(
                    &stream,
                    &self.lib.cram16_batched_ipf_f64,
                    "cram16_batched_ipf_f64",
                )?
                .int(&c_i32)
                .int(&n_rows_i32)
                .int(&nnz_i32)
                .src_i32(&d_rp, n_rows + 1)
                .src_i32(&d_ci, nnz)
                .src_f64(&bufs.vals, c * nnz)
                .src_f64(&bufs.dt, c)
                .int(&m_sub_i32)
                .int(&clamp_i32)
                .src_f64(&bufs.init, c * n_rows)
                .dst_f64(&mut bufs.out, c * n_rows)
                .dst_f64(&mut bufs.work_re, c * mat_stride)
                .dst_f64(&mut bufs.work_im, c * mat_stride)
                .dst_f64(&mut bufs.rhs_re, c * n_rows)
                .dst_f64(&mut bufs.rhs_im, c * n_rows)
                .launch(grid_x, 128)?;
                rem -= c;
            }
            Ok(())
        })?;
        let bytes = n_zones * (nnz * 8 + n_rows * 16 + mat_stride * 16);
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests assert CSR validation and NaN rejection paths"
)]
mod tests {
    use super::*;

    #[test]
    fn validate_cram_csr_rejects_bad_indices_and_zero_m_sub() {
        let rp = [0_i32, 1, 2];
        let ci = [0_i32, 1];
        assert!(validate_cram_csr_inputs(2, &rp, &ci, 1).is_ok());
        // m_sub == 0 would silently return zeros on device.
        assert!(validate_cram_csr_inputs(2, &rp, &ci, 0).is_err());
        // Out-of-bounds column index must fail C29 validation before GPU upload.
        assert!(validate_cram_csr_inputs(2, &rp, &[0, 2], 1).is_err());
        assert!(validate_cram_csr_inputs(2, &rp, &[-1, 1], 1).is_err());
        // Non-monotone row_ptr must fail.
        assert!(validate_cram_csr_inputs(2, &[0, 2, 1], &ci, 1).is_err());
        // Wrong final row_ptr must fail.
        assert!(validate_cram_csr_inputs(2, &[0, 1, 3], &ci, 1).is_err());
    }

    #[test]
    fn unpack_cram_chunk_rejects_nan_singular_pivot() {
        let init0 = [1.0_f64, 0.0];
        let init1 = [1.0_f64, 0.0];
        let mut zones = Vec::new();
        let mut max_err = 0.0_f64;
        // Zone 1 contains NAN from singular complex LU pivot; must return Err, never 0.0.
        let res = unpack_and_check_cram_chunk(
            2,
            &[&init0, &init1],
            &[0.5, 0.5, f64::NAN, 0.0],
            &mut zones,
            &mut max_err,
        );
        assert!(matches!(res, Err(CudaError::NonConverged(_))));

        // Valid finite inventories succeed and track atom conservation error.
        zones.clear();
        max_err = 0.0;
        unpack_and_check_cram_chunk(
            2,
            &[&init0, &init1],
            &[0.4, 0.6, 0.25, 0.75],
            &mut zones,
            &mut max_err,
        )
        .unwrap();
        assert_eq!(zones.len(), 2);
        assert!(max_err <= 1.0e-15);
    }
}
