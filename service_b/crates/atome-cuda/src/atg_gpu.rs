// SPDX-License-Identifier: MIT

//! Insight 1: Blackwell `INT8 -> i64 -> FP64` multi-slice (`IDP4A` / `__dp4a`) batched GEMM
//! benchmark driver and CSV formatter comparing ATG `S = 4, 6, 8` against native `1:64` FP64.

use std::fmt::Write as _;
use std::path::Path;

use crate::CudaError;
#[cfg(feature = "cuda")]
use atome_neutronics::atg::{AtgDyadicCertifier, PackedOzakiMatrix, rel_l2_err};

// - enumerations section                                                             - //

/// Production dispatch policy for [`GpuAtgInt8Engine::gemm_batched_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtgGemmMode {
    /// Selects `OzakiTiled` / `OzakiDp4a` on `1:64`-FP64 GPUs (`sm_120`, `sm_89`, `sm_75`)
    /// and native `FP64` on `1:2`-FP64 datacenter GPUs (`sm_80`, `sm_90`, `sm_100`).
    Auto,
    /// Shared-memory tiled (`32x32x32`) `mma.sync.m16n8k32` `INT8 -> i64 -> FP64` kernel.
    OzakiTiled,
    /// Untiled L1-resident `__dp4a` `INT8 -> i64 -> FP64` kernel (best for small `<= 33` dims).
    OzakiDp4a,
    /// Native IEEE-754 `FP64` batched GEMM reference kernel.
    NativeFp64,
}

// - structures section                                                               - //

/// Certification metadata returned alongside [`GpuAtgInt8Engine::gemm_batched_f64`] results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtgGemmCert {
    /// Resolved execution path used for this call.
    pub mode: AtgGemmMode,
    /// Number of signed `INT8` Ozaki slices (`0` for native `FP64`).
    pub n_slices: usize,
    /// Maximum observed `|diag_acc|` across all output elements (`0` for native `FP64`).
    pub max_abs_i64_acc: i64,
    /// `true` iff Two-Error guard certified `G_q == 0` with zero wraparound.
    pub wraparound_free: bool,
}

/// One `(case, precision_mode)` timing and accuracy row from the ATG INT8 benchmark.
#[derive(Clone, Debug)]
pub struct AtgInt8BenchRow {
    /// Workload label (e.g. `scatter_33g`, `cram_64`, `dense_128`).
    pub case_name: String,
    /// Batch count `B`.
    pub batch: usize,
    /// Matrix row count `M`.
    pub m: usize,
    /// Matrix column / inner count `N == K`.
    pub n: usize,
    /// Inner contraction count `K`.
    pub k: usize,
    /// Mode label (`fp64_native` or `atg_s4` / `atg_s6` / `atg_s8`).
    pub mode: String,
    /// Number of signed `INT8` Ozaki slices (`0` for native FP64).
    pub n_slices: usize,
    /// Median kernel runtime `[ms]`.
    pub median_ms: f64,
    /// Effective FP64-equivalent throughput `[GFLOP/s]`.
    pub eff_gflops: f64,
    /// Speedup relative to `fp64_native` of the same workload.
    pub speedup_vs_fp64: f64,
    /// Relative `L2` error vs. `fp64_native`.
    pub rel_l2_err: f64,
    /// Maximum observed `|diag_acc|` across all elements (`0` for native FP64).
    pub max_abs_i64_acc: i64,
    /// `true` iff Two-Error guard certifies `G_q == 0` with zero wraparound.
    pub wraparound_free: bool,
}

// - functions section                                                                - //

/// Formats `rows` as CSV (`atg_int8_bench.csv`).
#[must_use]
pub fn format_atg_int8_csv(rows: &[AtgInt8BenchRow]) -> String {
    let mut out = String::from(
        "case,batch,m,n,k,mode,n_slices,median_ms,eff_gflops,speedup_vs_fp64,rel_l2_err,max_abs_i64_acc,wraparound_free\n",
    );
    for r in rows {
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{:.6},{:.3},{:.3},{:.3e},{},{}",
            r.case_name,
            r.batch,
            r.m,
            r.n,
            r.k,
            r.mode,
            r.n_slices,
            r.median_ms,
            r.eff_gflops,
            r.speedup_vs_fp64,
            r.rel_l2_err,
            r.max_abs_i64_acc,
            r.wraparound_free
        );
    }
    out
}

/// Writes `rows` to `path` as CSV.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on filesystem write failure.
pub fn write_atg_int8_csv(
    path: &Path,
    rows: &[AtgInt8BenchRow],
) -> Result<(), CudaError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            CudaError::InvalidInput(format!("mkdir {}: {e}", parent.display()))
        })?;
    }
    std::fs::write(path, format_atg_int8_csv(rows))
        .map_err(|e| CudaError::InvalidInput(format!("write {}: {e}", path.display())))
}

/// Builds deterministic multi-scale `A` and `B^T` test matrices for workload `(batch, m, n, k)`.
#[must_use]
pub fn build_deterministic_gemm_inputs(
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; batch * m * k];
    let mut b_t = vec![0.0_f64; batch * n * k];
    let mut rng = 0xA76_0123_4567_89AB_u64;
    let mut next_f = || -> f64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let bits = u32::try_from(rng & 0xFFFF_FFFF).unwrap_or(0);
        2.0 * (f64::from(bits) / 4_294_967_296.0) - 1.0
    };
    for b in 0..batch {
        for r in 0..m {
            let scale = if r % 3 == 0 {
                1.0
            } else if r % 3 == 1 {
                1.0e-2
            } else {
                1.0e-4
            };
            let off = (b * m + r) * k;
            for p in 0..k {
                a[off + p] = scale * next_f();
            }
        }
        for c in 0..n {
            let off = (b * n + c) * k;
            for p in 0..k {
                b_t[off + p] = next_f();
            }
        }
    }
    (a, b_t)
}

/// Benchmarks `atg_ozaki_gemm_batched_s8_f64` (`S = 4, 6, 8`) vs. `atg_fp64_gemm_batched_ref`
/// across dense `33G` scatter, `CRAM`-scale `64x64`, and `128x128` batched workloads.
#[cfg(feature = "cuda")]
pub struct GpuAtgInt8Engine<'a> {
    rt: &'a crate::context::CudaRuntime,
    lib: &'a crate::kernels::GpuKernelLibrary,
}

#[cfg(feature = "cuda")]
impl<'a> GpuAtgInt8Engine<'a> {
    // constructors
    /// Binds the engine to an active CUDA runtime and compiled kernel library.
    #[must_use]
    pub const fn new(
        rt: &'a crate::context::CudaRuntime,
        lib: &'a crate::kernels::GpuKernelLibrary,
    ) -> Self {
        Self { rt, lib }
    }

    // functions
    /// Computes `C_b = A_b * B_b^T` using the requested [`AtgGemmMode`] dispatch policy.
    ///
    /// Under [`AtgGemmMode::Auto`], dispatches the certified multi-slice `INT8` path on
    /// `1:64`-FP64 GPUs (`sm_120`, `sm_89`, `sm_75`) — selecting `OzakiTiled` (`mma.sync.m16n8k32`)
    /// when `m >= 32 && n >= 32` and `OzakiDp4a` below `32` — and native `FP64` on `1:2`-FP64
    /// datacenter GPUs (`sm_80`, `sm_90`, `sm_100`).
    ///
    /// # Errors
    /// Returns [`CudaError`] on shape mismatch, packing, allocation, launch, or transfer failure.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "production batched GEMM dispatcher across native FP64, dp4a, and tiled Tensor-Core paths"
    )]
    pub fn gemm_batched_f64(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        a_f64: &[f64],
        b_t_f64: &[f64],
        target_rel_tol: f64,
        mode: AtgGemmMode,
    ) -> Result<(Vec<f64>, AtgGemmCert), CudaError> {
        let a_len = batch * m * k;
        let b_len = batch * n * k;
        if a_f64.len() != a_len || b_t_f64.len() != b_len {
            return Err(CudaError::InvalidInput(format!(
                "gemm_batched_f64 shape mismatch: got ({}, {}), expected ({a_len}, {b_len})",
                a_f64.len(),
                b_t_f64.len()
            )));
        }
        let resolved = match mode {
            AtgGemmMode::Auto => {
                if self.rt.info.arch.prefers_ozaki_int8() {
                    if m >= 32 && n >= 32 {
                        AtgGemmMode::OzakiTiled
                    } else {
                        AtgGemmMode::OzakiDp4a
                    }
                } else {
                    AtgGemmMode::NativeFp64
                }
            }
            other => other,
        };
        let stream = self.rt.context().default_stream();
        let total_out = batch * m * n;
        let b_i32 = i32::try_from(batch)
            .map_err(|_| CudaError::InvalidInput("batch overflow i32".to_owned()))?;
        let m_i32 = i32::try_from(m)
            .map_err(|_| CudaError::InvalidInput("m overflow i32".to_owned()))?;
        let n_i32 = i32::try_from(n)
            .map_err(|_| CudaError::InvalidInput("n overflow i32".to_owned()))?;
        let k_i32 = i32::try_from(k)
            .map_err(|_| CudaError::InvalidInput("k overflow i32".to_owned()))?;

        if resolved == AtgGemmMode::NativeFp64 {
            let d_a = stream
                .clone_htod(a_f64)
                .map_err(|e| CudaError::Device(format!("htod a_f64: {e:?}")))?;
            let d_b = stream
                .clone_htod(b_t_f64)
                .map_err(|e| CudaError::Device(format!("htod b_t_f64: {e:?}")))?;
            let mut d_c = stream
                .alloc_zeros::<f64>(total_out)
                .map_err(|e| CudaError::Device(format!("alloc c: {e:?}")))?;
            let grid = crate::kernels::checked_grid_1d(total_out, 256)?;
            crate::launch::CheckedLaunch::new(
                &stream,
                &self.lib.atg_fp64_gemm_batched_ref,
                "atg_fp64_gemm_batched_ref",
            )?
            .int(&b_i32)
            .int(&m_i32)
            .int(&n_i32)
            .int(&k_i32)
            .src_f64(&d_a, a_len)
            .src_f64(&d_b, b_len)
            .dst_f64(&mut d_c, total_out)
            .launch(grid, 256)?;
            let out = stream
                .clone_dtoh(&d_c)
                .map_err(|e| CudaError::Device(format!("dtoh c: {e:?}")))?;
            return Ok((
                out,
                AtgGemmCert {
                    mode: resolved,
                    n_slices: 0,
                    max_abs_i64_acc: 0,
                    wraparound_free: true,
                },
            ));
        }

        let budget = AtgDyadicCertifier::plan(target_rel_tol, k)
            .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
        let n_slices = budget.n_slices;
        let s_i32 = i32::try_from(n_slices)
            .map_err(|_| CudaError::InvalidInput("n_slices overflow".to_owned()))?;
        let k_words = k.div_ceil(4);
        let kw_i32 = i32::try_from(k_words)
            .map_err(|_| CudaError::InvalidInput("kw overflow i32".to_owned()))?;
        let mut a_packed = Vec::with_capacity(batch * n_slices * m * k_words);
        let mut b_packed = Vec::with_capacity(batch * n_slices * n * k_words);
        let mut exp_a = Vec::with_capacity(batch * m);
        let mut exp_b = Vec::with_capacity(batch * n);
        for b_idx in 0..batch {
            let pa = PackedOzakiMatrix::from_row_major_f64(
                &a_f64[b_idx * m * k..(b_idx + 1) * m * k],
                m,
                k,
                n_slices,
            )
            .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
            let pb = PackedOzakiMatrix::from_row_major_f64(
                &b_t_f64[b_idx * n * k..(b_idx + 1) * n * k],
                n,
                k,
                n_slices,
            )
            .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
            a_packed.extend_from_slice(&pa.packed_s8x4);
            b_packed.extend_from_slice(&pb.packed_s8x4);
            exp_a.extend_from_slice(&pa.row_exps);
            exp_b.extend_from_slice(&pb.row_exps);
        }
        let d_a = stream
            .clone_htod(&a_packed)
            .map_err(|e| CudaError::Device(format!("htod a_packed: {e:?}")))?;
        let d_b = stream
            .clone_htod(&b_packed)
            .map_err(|e| CudaError::Device(format!("htod b_packed: {e:?}")))?;
        let d_ea = stream
            .clone_htod(&exp_a)
            .map_err(|e| CudaError::Device(format!("htod exp_a: {e:?}")))?;
        let d_eb = stream
            .clone_htod(&exp_b)
            .map_err(|e| CudaError::Device(format!("htod exp_b: {e:?}")))?;
        let mut d_c = stream
            .alloc_zeros::<f64>(total_out)
            .map_err(|e| CudaError::Device(format!("alloc c: {e:?}")))?;
        let mut d_acc = stream
            .alloc_zeros::<i64>(total_out)
            .map_err(|e| CudaError::Device(format!("alloc max_acc: {e:?}")))?;

        let (func, fname, grid) = if resolved == AtgGemmMode::OzakiTiled {
            let tiles = m.div_ceil(32) * n.div_ceil(32);
            let grid_tiles = u32::try_from(batch * tiles).map_err(|_| {
                CudaError::InvalidInput("tiled grid overflow u32".to_owned())
            })?;
            (
                &self.lib.atg_ozaki_gemm_tiled_s8_f64,
                "atg_ozaki_gemm_tiled_s8_f64",
                grid_tiles,
            )
        } else {
            (
                &self.lib.atg_ozaki_gemm_batched_s8_f64,
                "atg_ozaki_gemm_batched_s8_f64",
                crate::kernels::checked_grid_1d(total_out, 256)?,
            )
        };
        crate::launch::CheckedLaunch::new(&stream, func, fname)?
            .int(&b_i32)
            .int(&m_i32)
            .int(&n_i32)
            .int(&kw_i32)
            .int(&s_i32)
            .src_i32(&d_a, batch * n_slices * m * k_words)
            .src_i32(&d_b, batch * n_slices * n * k_words)
            .src_i32(&d_ea, batch * m)
            .src_i32(&d_eb, batch * n)
            .dst_f64(&mut d_c, total_out)
            .dst_i64(&mut d_acc, total_out)
            .launch(grid, 256)?;
        let out = stream
            .clone_dtoh(&d_c)
            .map_err(|e| CudaError::Device(format!("dtoh c: {e:?}")))?;
        let acc = stream
            .clone_dtoh(&d_acc)
            .map_err(|e| CudaError::Device(format!("dtoh max_acc: {e:?}")))?;
        let max_abs_i64_acc = acc.into_iter().fold(0_i64, i64::max);
        Ok((
            out,
            AtgGemmCert {
                mode: resolved,
                n_slices,
                max_abs_i64_acc,
                wraparound_free: budget.wraparound_free,
            },
        ))
    }

    /// Runs the three-workload Blackwell `INT8 -> i64 -> FP64` (tiled Tensor-Core `mma.sync`
    /// and L1 `__dp4a` on `scatter_33g`) vs. native `FP64` suite.
    ///
    /// # Errors
    /// Returns [`CudaError`] on packing, allocation, launch, or transfer failure.
    #[allow(
        clippy::too_many_lines,
        reason = "runs matched FP64 and S=4/6/8 packed INT8 CUDA benchmarks with event timing"
    )]
    pub fn benchmark_atg_int8_vs_fp64(
        &self,
        warmup: usize,
        iters: usize,
    ) -> Result<Vec<AtgInt8BenchRow>, CudaError> {
        const CASES: [(&str, usize, usize, usize, usize); 3] = [
            ("scatter_33g", 2048, 33, 33, 33),
            ("cram_64x64", 256, 64, 64, 64),
            ("dense_128x128", 64, 128, 128, 128),
        ];
        const MAX_S: usize = 8;
        let stream = self.rt.context().default_stream();
        let mut rows = Vec::with_capacity(CASES.len() * 7);

        for (case_name, batch, m, n, k) in CASES {
            let (a_host, b_t_host) = build_deterministic_gemm_inputs(batch, m, n, k);
            let k_words = k.div_ceil(4);
            let total_out = batch * m * n;
            let flops = 2.0
                * atome_kernel::cast::usize_to_f64(batch)
                * atome_kernel::cast::usize_to_f64(m)
                * atome_kernel::cast::usize_to_f64(n)
                * atome_kernel::cast::usize_to_f64(k);
            let block = 256_u32;
            let grid_1d = crate::kernels::checked_grid_1d(total_out, block)?;
            let tiles = m.div_ceil(32) * n.div_ceil(32);
            let grid_tc = u32::try_from(batch * tiles).map_err(|_| {
                CudaError::InvalidInput("tiled grid overflow u32".to_owned())
            })?;

            // Upload FP64 inputs.
            let d_a_f64 = stream
                .clone_htod(&a_host)
                .map_err(|e| CudaError::Device(format!("htod a_f64: {e:?}")))?;
            let d_b_f64 = stream
                .clone_htod(&b_t_host)
                .map_err(|e| CudaError::Device(format!("htod b_t_f64: {e:?}")))?;
            let mut d_c_ref = stream
                .alloc_zeros::<f64>(total_out)
                .map_err(|e| CudaError::Device(format!("alloc c_ref: {e:?}")))?;

            let b_i32 = i32::try_from(batch)
                .map_err(|_| CudaError::InvalidInput("batch overflow i32".to_owned()))?;
            let m_i32 = i32::try_from(m)
                .map_err(|_| CudaError::InvalidInput("m overflow i32".to_owned()))?;
            let n_i32 = i32::try_from(n)
                .map_err(|_| CudaError::InvalidInput("n overflow i32".to_owned()))?;
            let k_i32 = i32::try_from(k)
                .map_err(|_| CudaError::InvalidInput("k overflow i32".to_owned()))?;
            let kw_i32 = i32::try_from(k_words)
                .map_err(|_| CudaError::InvalidInput("kw overflow i32".to_owned()))?;

            let fp64_samples =
                crate::gpu_bench::time_cuda_events(&stream, warmup, iters, || {
                    crate::launch::CheckedLaunch::new(
                        &stream,
                        &self.lib.atg_fp64_gemm_batched_ref,
                        "atg_fp64_gemm_batched_ref",
                    )?
                    .int(&b_i32)
                    .int(&m_i32)
                    .int(&n_i32)
                    .int(&k_i32)
                    .src_f64(&d_a_f64, batch * m * k)
                    .src_f64(&d_b_f64, batch * n * k)
                    .dst_f64(&mut d_c_ref, total_out)
                    .launch(grid_1d, block)
                })?;
            let fp64_med_ms =
                crate::gpu_bench::compute_timing_stats(&fp64_samples)?.median_ms;
            let fp64_gflops = flops / (fp64_med_ms * 1.0e6);
            let c_ref = stream
                .clone_dtoh(&d_c_ref)
                .map_err(|e| CudaError::Device(format!("dtoh c_ref: {e:?}")))?;

            rows.push(AtgInt8BenchRow {
                case_name: case_name.to_owned(),
                batch,
                m,
                n,
                k,
                mode: "fp64_native".to_owned(),
                n_slices: 0,
                median_ms: fp64_med_ms,
                eff_gflops: fp64_gflops,
                speedup_vs_fp64: 1.0,
                rel_l2_err: 0.0,
                max_abs_i64_acc: 0,
                wraparound_free: true,
            });

            // Pack all batches once at MAX_S = 8 slices, then time S = 4, 6, 8.
            let mut a_packed = Vec::with_capacity(batch * MAX_S * m * k_words);
            let mut b_packed = Vec::with_capacity(batch * MAX_S * n * k_words);
            let mut exp_a = Vec::with_capacity(batch * m);
            let mut exp_b = Vec::with_capacity(batch * n);
            for b_idx in 0..batch {
                let pa = PackedOzakiMatrix::from_row_major_f64(
                    &a_host[b_idx * m * k..(b_idx + 1) * m * k],
                    m,
                    k,
                    MAX_S,
                )
                .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
                let pb = PackedOzakiMatrix::from_row_major_f64(
                    &b_t_host[b_idx * n * k..(b_idx + 1) * n * k],
                    n,
                    k,
                    MAX_S,
                )
                .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
                a_packed.extend_from_slice(&pa.packed_s8x4);
                b_packed.extend_from_slice(&pb.packed_s8x4);
                exp_a.extend_from_slice(&pa.row_exps);
                exp_b.extend_from_slice(&pb.row_exps);
            }

            let d_a_p = stream
                .clone_htod(&a_packed)
                .map_err(|e| CudaError::Device(format!("htod a_packed: {e:?}")))?;
            let d_b_p = stream
                .clone_htod(&b_packed)
                .map_err(|e| CudaError::Device(format!("htod b_packed: {e:?}")))?;
            let d_ea = stream
                .clone_htod(&exp_a)
                .map_err(|e| CudaError::Device(format!("htod exp_a: {e:?}")))?;
            let d_eb = stream
                .clone_htod(&exp_b)
                .map_err(|e| CudaError::Device(format!("htod exp_b: {e:?}")))?;
            let mut d_c_s8 = stream
                .alloc_zeros::<f64>(total_out)
                .map_err(|e| CudaError::Device(format!("alloc c_s8: {e:?}")))?;
            let mut d_max_acc = stream
                .alloc_zeros::<i64>(total_out)
                .map_err(|e| CudaError::Device(format!("alloc max_acc: {e:?}")))?;

            let modes: &[(&str, bool)] = if m <= 33 {
                &[("dp4a", false), ("tc", true)]
            } else {
                &[("tc", true)]
            };

            for n_slices in [4_usize, 6, 8] {
                let s_i32 = i32::try_from(n_slices).map_err(|_| {
                    CudaError::InvalidInput("n_slices overflow".to_owned())
                })?;
                let budget = AtgDyadicCertifier::certify_slices(n_slices, k)
                    .map_err(|e| CudaError::InvalidInput(e.to_string()))?;
                let (d_a_cur, d_b_cur) = if n_slices == MAX_S {
                    (d_a_p.clone(), d_b_p.clone())
                } else {
                    let mut ap_s = Vec::with_capacity(batch * n_slices * m * k_words);
                    let mut bp_s = Vec::with_capacity(batch * n_slices * n * k_words);
                    for b_idx in 0..batch {
                        let abase = b_idx * MAX_S * m * k_words;
                        let bbase = b_idx * MAX_S * n * k_words;
                        ap_s.extend_from_slice(
                            &a_packed[abase..abase + n_slices * m * k_words],
                        );
                        bp_s.extend_from_slice(
                            &b_packed[bbase..bbase + n_slices * n * k_words],
                        );
                    }
                    let da = stream
                        .clone_htod(&ap_s)
                        .map_err(|e| CudaError::Device(format!("htod ap_s: {e:?}")))?;
                    let db = stream
                        .clone_htod(&bp_s)
                        .map_err(|e| CudaError::Device(format!("htod bp_s: {e:?}")))?;
                    (da, db)
                };

                for &(tag, use_tiled) in modes {
                    let (func, fname, grid) = if use_tiled {
                        (
                            &self.lib.atg_ozaki_gemm_tiled_s8_f64,
                            "atg_ozaki_gemm_tiled_s8_f64",
                            grid_tc,
                        )
                    } else {
                        (
                            &self.lib.atg_ozaki_gemm_batched_s8_f64,
                            "atg_ozaki_gemm_batched_s8_f64",
                            grid_1d,
                        )
                    };
                    let samples = crate::gpu_bench::time_cuda_events(
                        &stream,
                        warmup,
                        iters,
                        || {
                            crate::launch::CheckedLaunch::new(&stream, func, fname)?
                                .int(&b_i32)
                                .int(&m_i32)
                                .int(&n_i32)
                                .int(&kw_i32)
                                .int(&s_i32)
                                .src_i32(&d_a_cur, batch * n_slices * m * k_words)
                                .src_i32(&d_b_cur, batch * n_slices * n * k_words)
                                .src_i32(&d_ea, batch * m)
                                .src_i32(&d_eb, batch * n)
                                .dst_f64(&mut d_c_s8, total_out)
                                .dst_i64(&mut d_max_acc, total_out)
                                .launch(grid, block)
                        },
                    )?;
                    let med_ms =
                        crate::gpu_bench::compute_timing_stats(&samples)?.median_ms;
                    let gflops = flops / (med_ms * 1.0e6);
                    let c_s8 = stream
                        .clone_dtoh(&d_c_s8)
                        .map_err(|e| CudaError::Device(format!("dtoh c_s8: {e:?}")))?;
                    let max_acc_vec = stream
                        .clone_dtoh(&d_max_acc)
                        .map_err(|e| CudaError::Device(format!("dtoh max_acc: {e:?}")))?;
                    let max_acc = max_acc_vec.into_iter().fold(0_i64, i64::max);
                    let err = rel_l2_err(&c_ref, &c_s8);

                    rows.push(AtgInt8BenchRow {
                        case_name: case_name.to_owned(),
                        batch,
                        m,
                        n,
                        k,
                        mode: format!("atg_s{n_slices}_{tag}"),
                        n_slices,
                        median_ms: med_ms,
                        eff_gflops: gflops,
                        speedup_vs_fp64: fp64_med_ms / med_ms.max(1.0e-9),
                        rel_l2_err: err,
                        max_abs_i64_acc: max_acc,
                        wraparound_free: budget.wraparound_free,
                    });
                }
            }
        }
        Ok(rows)
    }
}
