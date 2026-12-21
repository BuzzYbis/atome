// SPDX-License-Identifier: MIT

//! Dedicated CUDA micro-benchmarking, CUDA-Event kernel timing, stage breakdown,
//! device peak-bandwidth lookup, and `--compare` regression reporting for performance tuning.
//!
//! Outputs live exclusively under `export/gpu_bench/` and are intentionally excluded from
//! `ATOME-BENCH-01` (`main_benchmarks.pdf`).

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use crate::CudaError;
use atome_kernel::cast::usize_to_f64;

use crate::context::GpuArch;

// - structures section                                                               - //

/// Hardware peak memory bandwidth `[GB/s]` and roadmap M10/M8c performance gate thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPeakSpec {
    /// Theoretical peak device memory bandwidth `[GB/s]`.
    pub peak_bw_gbps: f64,
    /// Provenance of [`Self::peak_bw_gbps`] (`"known_table"`, `"cuda_driver_attr"`, or `"fallback_default"`).
    pub bw_source: &'static str,
    /// M10 Feat 4 limit for full-core `220,560 x 33G` `SP3` steady state `[s]`.
    pub m10_sp3_33g_limit_s: f64,
    /// M10 Feat 4 resident single-core VRAM budget `[MiB]` (`<= 6 GiB`).
    pub m10_vram_limit_mib: f64,
    /// M8c sustained memory bandwidth efficiency target `[%]`.
    pub m8c_bw_eff_target_pct: f64,
}

impl Default for GpuPeakSpec {
    // required functions
    fn default() -> Self {
        Self {
            peak_bw_gbps: 300.0,
            bw_source: "fallback_default",
            m10_sp3_33g_limit_s: 1.0,
            m10_vram_limit_mib: 6144.0,
            m8c_bw_eff_target_pct: 65.0,
        }
    }
}

// - functions section                                                                - //

/// Looks up theoretical peak memory bandwidth `[GB/s]` for known NVIDIA datacenter/workstation GPUs.
#[must_use]
pub fn lookup_known_peak_bw_gbps(name: &str, arch: GpuArch) -> Option<f64> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("b200") {
        return Some(8000.0);
    }
    if lower.contains("h100") {
        return Some(if lower.contains("sxm") {
            3350.0
        } else {
            2000.0
        });
    }
    if lower.contains("rtx pro 6000")
        || lower.contains("rtx 5090")
        || arch == GpuArch::BLACKWELL_RTX
    {
        return Some(1792.0);
    }
    if lower.contains("a100") {
        return Some(if lower.contains("80gb") || lower.contains("sxm") {
            2039.0
        } else {
            1555.0
        });
    }
    if lower.contains("l40") {
        return Some(864.0);
    }
    if lower.contains("l4") {
        return Some(300.0);
    }
    if lower.contains("t4") {
        return Some(320.0);
    }
    None
}

// - structures section                                                               - //

/// Summary distribution statistics across repeated CUDA-Event timing samples `[ms]`.
#[derive(Clone, Debug, PartialEq)]
pub struct TimingStats {
    /// Sample count.
    pub iters: usize,
    /// Minimum duration `[ms]`.
    pub min_ms: f64,
    /// Median duration `[ms]`.
    pub median_ms: f64,
    /// 95th-percentile duration `[ms]`.
    pub p95_ms: f64,
    /// Maximum duration `[ms]`.
    pub max_ms: f64,
    /// Arithmetic mean duration `[ms]`.
    pub mean_ms: f64,
}

// - functions section                                                                - //

/// Computes sorted order statistics across finite non-negative sample durations `[ms]`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `samples_ms` is empty or contains non-finite values.
pub fn compute_timing_stats(samples_ms: &[f64]) -> Result<TimingStats, CudaError> {
    if samples_ms.is_empty() {
        return Err(CudaError::InvalidInput(
            "compute_timing_stats requires at least one sample".to_owned(),
        ));
    }
    if samples_ms.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(CudaError::InvalidInput(
            "compute_timing_stats encountered NaN/negative sample".to_owned(),
        ));
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min_ms = sorted[0];
    let max_ms = sorted[n - 1];
    let median_ms = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    };
    let p95_idx = ((n.saturating_sub(1)) * 95) / 100;
    let p95_ms = sorted[p95_idx];
    let mean_ms = sorted.iter().sum::<f64>() / usize_to_f64(n);
    Ok(TimingStats {
        iters: n,
        min_ms,
        median_ms,
        p95_ms,
        max_ms,
        mean_ms,
    })
}

// - structures section                                                               - //

/// Single micro-kernel or stage row written to `gpu_micro_bench.csv`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuKernelBenchRow {
    /// Kernel identifier (e.g. `spmv_bsr`, `pcg_1g`, `cram16`).
    pub kernel: String,
    /// Problem scale descriptor (e.g. `220560cells`).
    pub scale: String,
    /// Replica batch size (`1` for M8b single-core, `<= 64` for M8c).
    pub batch_size: usize,
    /// CUDA-Event duration statistics `[ms]`.
    pub stats: TimingStats,
    /// Estimated DRAM/PCIe bytes moved per timed iteration.
    pub bytes_per_iter: usize,
    /// Effective throughput `[GB/s]` computed at median duration.
    pub bw_gbps: f64,
    /// Device theoretical peak bandwidth `[GB/s]`.
    pub peak_bw_gbps: f64,
    /// Achieved fraction of device peak memory bandwidth `[%]`.
    pub bw_eff_pct: f64,
    /// Resident device memory sampled after execution `[MiB]`.
    pub vram_mib: f64,
    /// Human-readable target gate description (`>=65% peak` or `<=1.0s`).
    pub gate_target: String,
    /// Gate outcome (`PASS`, `FAIL`, or `INFO`).
    pub gate_status: String,
}

impl GpuKernelBenchRow {
    // constructors
    /// Builds a [`GpuKernelBenchRow`] from measured timing samples `[ms]` and evaluates its gate.
    ///
    /// # Errors
    /// Propagates validation errors from [`compute_timing_stats`].
    #[allow(
        clippy::too_many_arguments,
        reason = "constructs one complete micro-benchmark row with hardware peak reference and gate status"
    )]
    pub fn from_samples(
        kernel: impl Into<String>,
        scale: impl Into<String>,
        batch_size: usize,
        samples_ms: &[f64],
        bytes_per_iter: usize,
        peak_spec: &GpuPeakSpec,
        vram_mib: f64,
        gate_target: impl Into<String>,
        gate_passed: Option<bool>,
    ) -> Result<Self, CudaError> {
        let stats = compute_timing_stats(samples_ms)?;
        let secs = (stats.median_ms * 1.0e-3).max(1.0e-9);
        let bw_gbps = (usize_to_f64(bytes_per_iter) / 1.0e9) / secs;
        let bw_eff_pct = if peak_spec.peak_bw_gbps > 0.0 {
            100.0 * bw_gbps / peak_spec.peak_bw_gbps
        } else {
            0.0
        };
        let gate_status = match gate_passed {
            Some(true) => "PASS".to_owned(),
            Some(false) => "FAIL".to_owned(),
            None => "INFO".to_owned(),
        };
        Ok(Self {
            kernel: kernel.into(),
            scale: scale.into(),
            batch_size,
            stats,
            bytes_per_iter,
            bw_gbps,
            peak_bw_gbps: peak_spec.peak_bw_gbps,
            bw_eff_pct,
            vram_mib,
            gate_target: gate_target.into(),
            gate_status,
        })
    }
}

/// Wall-time attribution row for the 5-stage `220,560 x 33G` `1G-odCMFD` profile.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuStageBreakdownRow {
    /// Stage name (`setup_upload`, `h2d_copy`, `gpu_fine_pcg`, `d2h_copy`, `host_cmfd_coarse`, ...).
    pub stage: String,
    /// Measured wall time `[s]`.
    pub wall_s: f64,
    /// Percentage of total `33G` solver wall time `[%]`.
    pub pct_of_total: f64,
    /// Context / iteration counts.
    pub notes: String,
}

/// Measured sub-stage timings from one `220,560 x 33G` `GpuCmfdSweeper` run.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuCmfdStageProfile {
    /// Device BSR/dedup setup & upload time `[s]`.
    pub setup_upload_s: f64,
    /// Cumulative host-to-device vector upload time `[s]` inside `sweep_into_device`.
    pub h2d_s: f64,
    /// Cumulative GPU within-group PCG execution time `[s]` inside `sweep_into_device`.
    pub gpu_fine_pcg_s: f64,
    /// Cumulative device-to-host flux readback time `[s]` inside `sweep_into_device`.
    pub d2h_s: f64,
    /// Cumulative host CPU `1G-odCMFD` condensation + coarse Krylov + prolongation time `[s]`.
    pub host_cmfd_coarse_s: f64,
    /// Total end-to-end `33G` `CMFD` solve wall time `[s]`.
    pub total_s: f64,
    /// Outer CMFD cycles executed.
    pub cmfd_cycles: usize,
    /// Total fine-group sweeps executed.
    pub fine_sweeps: usize,
    /// Converged multiplication factor `k_eff`.
    pub keff: f64,
    /// Cumulative GPU bytes transferred.
    pub bytes_moved: usize,
    /// Resident device VRAM after solve `[MiB]`.
    pub peak_vram_mib: f64,
    /// Whether the device-resident `odCMFD` path ran (same stages, resident meanings in the notes).
    pub resident: bool,
    /// Device coarse node eigensolves inside `host_cmfd_coarse_s` (resident path) `[s]`.
    pub device_coarse_s: f64,
    /// Cumulative active within-group PCG iterations across all fine sweeps.
    pub total_pcg_iters: usize,
    /// Analytical device bytes moved across all fine-sweep PCG iterations.
    pub device_bytes: usize,
}

/// Side-by-side comparison row for `f32` vs. `f64` block-Jacobi GPU preconditioner ablation.
#[derive(Clone, Debug, PartialEq)]
pub struct PrecondAblationRow {
    /// Preconditioner precision label (`"f32"` or `"f64"`).
    pub precond: String,
    /// Mean active PCG iterations on isolated group-0 `pcg_1g`.
    pub pcg_1g_iters: f64,
    /// Median wall time on isolated `pcg_1g` `[ms]`.
    pub pcg_1g_median_ms: f64,
    /// Analytical effective throughput on isolated `pcg_1g` `[GB/s]`.
    pub pcg_1g_eff_bw_gbs: f64,
    /// Outer `1G-odCMFD` cycles on the full `33G` Superphénix solve.
    pub spx33g_cmfd_cycles: usize,
    /// Total active within-group PCG iterations on the full `33G` solve.
    pub spx33g_pcg_iters: usize,
    /// End-to-end wall time of the full `33G` solve `[s]`.
    pub spx33g_total_s: f64,
    /// Fine-sweep GPU PCG wall time inside the full `33G` solve `[s]`.
    pub spx33g_fine_pcg_s: f64,
    /// Analytical effective throughput during fine sweeps (`device_bytes / fine_pcg_s`) `[GB/s]`.
    pub spx33g_eff_bw_gbs: f64,
    /// Peak resident VRAM sampled after the `33G` solve `[MiB]`.
    pub spx33g_peak_vram_mib: f64,
    /// Converged `33G` multiplication factor `k_eff`.
    pub keff: f64,
    /// Reactivity difference vs. the `f64` preconditioner run `[pcm]`.
    pub dk_vs_f64_pcm: f64,
}

// - functions section                                                                - //

/// Converts [`GpuCmfdStageProfile`] into ordered [`GpuStageBreakdownRow`] entries summing to `100%`.
#[must_use]
pub fn stage_rows_from_spx33g(p: &GpuCmfdStageProfile) -> Vec<GpuStageBreakdownRow> {
    let total = p.total_s.max(1.0e-9);
    let accounted =
        p.setup_upload_s + p.h2d_s + p.gpu_fine_pcg_s + p.d2h_s + p.host_cmfd_coarse_s;
    let other_s = (p.total_s - accounted).max(0.0);
    let pct = |s: f64| 100.0 * s / total;
    let (cycles, sweeps) = (p.cmfd_cycles, p.fine_sweeps);
    let notes = if p.resident {
        [
            "Resident tables + BSR/dedup upload & NVRTC diag_inv".to_owned(),
            format!("{cycles} prolongation ratio uploads (+ warm start)"),
            format!("33G device sweeps: scatter + PCG + F x ({sweeps} sweeps)"),
            format!("{cycles} device restrictions + node data D2H"),
            format!(
                "{cycles} node assemblies (host) + coarse eigensolves (device {:.3} s) (keff={:.7})",
                p.device_coarse_s, p.keff
            ),
            "Device fission/deltas/residual + host driver".to_owned(),
        ]
    } else {
        [
            "BSR + dedup scatter upload & NVRTC diag_inv".to_owned(),
            format!("{sweeps} fine sweeps H2D rhs/x"),
            format!("33G within-group device PCG ({sweeps} sweeps)"),
            format!("{sweeps} fine sweeps D2H flux readback"),
            format!("{cycles} CPU 1G-odCMFD cycles (keff={:.7})", p.keff),
            "Host outer power/scatter bookkeeping".to_owned(),
        ]
    };
    let [n_setup, n_h2d, n_fine, n_d2h, n_cmfd, n_other] = notes;
    vec![
        GpuStageBreakdownRow {
            stage: "setup_upload".to_owned(),
            wall_s: p.setup_upload_s,
            pct_of_total: pct(p.setup_upload_s),
            notes: n_setup,
        },
        GpuStageBreakdownRow {
            stage: "h2d_copy".to_owned(),
            wall_s: p.h2d_s,
            pct_of_total: pct(p.h2d_s),
            notes: n_h2d,
        },
        GpuStageBreakdownRow {
            stage: "gpu_fine_pcg".to_owned(),
            wall_s: p.gpu_fine_pcg_s,
            pct_of_total: pct(p.gpu_fine_pcg_s),
            notes: n_fine,
        },
        GpuStageBreakdownRow {
            stage: "d2h_copy".to_owned(),
            wall_s: p.d2h_s,
            pct_of_total: pct(p.d2h_s),
            notes: n_d2h,
        },
        GpuStageBreakdownRow {
            stage: "host_cmfd_coarse".to_owned(),
            wall_s: p.host_cmfd_coarse_s,
            pct_of_total: pct(p.host_cmfd_coarse_s),
            notes: n_cmfd,
        },
        GpuStageBreakdownRow {
            stage: "other_overhead".to_owned(),
            wall_s: other_s,
            pct_of_total: pct(other_s),
            notes: n_other,
        },
        GpuStageBreakdownRow {
            stage: "total".to_owned(),
            wall_s: p.total_s,
            pct_of_total: 100.0,
            notes: format!("Peak VRAM {:.2} MiB", p.peak_vram_mib),
        },
    ]
}

// - structures section                                                               - //

/// Baseline-vs-current comparison row computed for `--compare <baseline_dir>`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuBenchCompareRow {
    /// Matched kernel name.
    pub kernel: String,
    /// Baseline median duration `[ms]`.
    pub base_median_ms: f64,
    /// Current median duration `[ms]`.
    pub cur_median_ms: f64,
    /// Ratio `base_median_ms / cur_median_ms` (`> 1.0` = faster).
    pub speedup: f64,
    /// Baseline `% peak BW`.
    pub base_bw_eff_pct: f64,
    /// Current `% peak BW`.
    pub cur_bw_eff_pct: f64,
    /// Change `cur_bw_eff_pct - base_bw_eff_pct`.
    pub delta_bw_eff_pct: f64,
    /// Change in resident VRAM `cur_vram_mib - base_vram_mib`.
    pub delta_vram_mib: f64,
}

// - functions section                                                                - //

/// Computes per-kernel diffs between `baseline` and `current` micro-benchmark runs.
#[must_use]
pub fn compare_bench_rows(
    baseline: &[GpuKernelBenchRow],
    current: &[GpuKernelBenchRow],
) -> Vec<GpuBenchCompareRow> {
    let mut out = Vec::new();
    for cur in current {
        if let Some(base) = baseline.iter().find(|b| b.kernel == cur.kernel) {
            let speedup = if cur.stats.median_ms > 0.0 {
                base.stats.median_ms / cur.stats.median_ms
            } else {
                0.0
            };
            out.push(GpuBenchCompareRow {
                kernel: cur.kernel.clone(),
                base_median_ms: base.stats.median_ms,
                cur_median_ms: cur.stats.median_ms,
                speedup,
                base_bw_eff_pct: base.bw_eff_pct,
                cur_bw_eff_pct: cur.bw_eff_pct,
                delta_bw_eff_pct: cur.bw_eff_pct - base.bw_eff_pct,
                delta_vram_mib: cur.vram_mib - base.vram_mib,
            });
        }
    }
    out
}

/// Replaces commas with semicolons so free-form notes never split CSV columns.
fn clean_csv_field(s: &str) -> String {
    s.replace(',', ";")
}

/// Writes `gpu_micro_bench.csv` cleanly without commas inside text fields.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on filesystem write failure.
pub fn write_micro_bench_csv(
    path: &Path,
    rows: &[GpuKernelBenchRow],
) -> Result<(), CudaError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            CudaError::InvalidInput(format!("mkdir {}: {e}", parent.display()))
        })?;
    }
    let mut f = fs::File::create(path).map_err(|e| {
        CudaError::InvalidInput(format!("create {}: {e}", path.display()))
    })?;
    writeln!(
        f,
        "kernel,scale,batch_size,iters,min_ms,median_ms,p95_ms,max_ms,mean_ms,bytes_per_iter,bw_gbps,peak_bw_gbps,bw_eff_pct,vram_mib,gate_target,gate_status"
    )
    .map_err(|e| CudaError::InvalidInput(format!("write hdr {}: {e}", path.display())))?;
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{:.4},{:.2},{:.2},{:.2},{},{}",
            clean_csv_field(&r.kernel),
            clean_csv_field(&r.scale),
            r.batch_size,
            r.stats.iters,
            r.stats.min_ms,
            r.stats.median_ms,
            r.stats.p95_ms,
            r.stats.max_ms,
            r.stats.mean_ms,
            r.bytes_per_iter,
            r.bw_gbps,
            r.peak_bw_gbps,
            r.bw_eff_pct,
            r.vram_mib,
            clean_csv_field(&r.gate_target),
            clean_csv_field(&r.gate_status),
        )
        .map_err(|e| {
            CudaError::InvalidInput(format!("write row {}: {e}", path.display()))
        })?;
    }
    Ok(())
}

/// Reads `gpu_micro_bench.csv` produced by [`write_micro_bench_csv`] for `--compare`.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on IO errors or malformed CSV rows.
pub fn read_micro_bench_csv(path: &Path) -> Result<Vec<GpuKernelBenchRow>, CudaError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| CudaError::InvalidInput(format!("read {}: {e}", path.display())))?;
    let mut rows = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        if line_no == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 16 {
            return Err(CudaError::InvalidInput(format!(
                "{}:{}: expected 16 CSV fields, got {}",
                path.display(),
                line_no + 1,
                cols.len()
            )));
        }
        let pf = |idx: usize, name: &str| -> Result<f64, CudaError> {
            cols[idx].trim().parse::<f64>().map_err(|e| {
                CudaError::InvalidInput(format!(
                    "{}:{}: bad {name} '{}': {e}",
                    path.display(),
                    line_no + 1,
                    cols[idx]
                ))
            })
        };
        let pu = |idx: usize, name: &str| -> Result<usize, CudaError> {
            cols[idx].trim().parse::<usize>().map_err(|e| {
                CudaError::InvalidInput(format!(
                    "{}:{}: bad {name} '{}': {e}",
                    path.display(),
                    line_no + 1,
                    cols[idx]
                ))
            })
        };
        rows.push(GpuKernelBenchRow {
            kernel: cols[0].trim().to_owned(),
            scale: cols[1].trim().to_owned(),
            batch_size: pu(2, "batch_size")?,
            stats: TimingStats {
                iters: pu(3, "iters")?,
                min_ms: pf(4, "min_ms")?,
                median_ms: pf(5, "median_ms")?,
                p95_ms: pf(6, "p95_ms")?,
                max_ms: pf(7, "max_ms")?,
                mean_ms: pf(8, "mean_ms")?,
            },
            bytes_per_iter: pu(9, "bytes_per_iter")?,
            bw_gbps: pf(10, "bw_gbps")?,
            peak_bw_gbps: pf(11, "peak_bw_gbps")?,
            bw_eff_pct: pf(12, "bw_eff_pct")?,
            vram_mib: pf(13, "vram_mib")?,
            gate_target: cols[14].trim().to_owned(),
            gate_status: cols[15].trim().to_owned(),
        });
    }
    Ok(rows)
}

/// Writes `gpu_stage_breakdown.csv` recording the 5-stage `220,560 x 33G` wall-time split.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on filesystem write failure.
pub fn write_stage_breakdown_csv(
    path: &Path,
    rows: &[GpuStageBreakdownRow],
) -> Result<(), CudaError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            CudaError::InvalidInput(format!("mkdir {}: {e}", parent.display()))
        })?;
    }
    let mut f = fs::File::create(path).map_err(|e| {
        CudaError::InvalidInput(format!("create {}: {e}", path.display()))
    })?;
    writeln!(f, "stage,wall_s,pct_of_total,notes").map_err(|e| {
        CudaError::InvalidInput(format!("write hdr {}: {e}", path.display()))
    })?;
    for r in rows {
        writeln!(
            f,
            "{},{:.6},{:.2},{}",
            clean_csv_field(&r.stage),
            r.wall_s,
            r.pct_of_total,
            clean_csv_field(&r.notes)
        )
        .map_err(|e| {
            CudaError::InvalidInput(format!("write row {}: {e}", path.display()))
        })?;
    }
    Ok(())
}

/// Writes `precond_ablation.csv` comparing `f32` vs. `f64` GPU block-Jacobi preconditioners.
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on filesystem write failure.
pub fn write_precond_ablation_csv(
    path: &Path,
    rows: &[PrecondAblationRow],
) -> Result<(), CudaError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            CudaError::InvalidInput(format!("mkdir {}: {e}", parent.display()))
        })?;
    }
    let mut f = fs::File::create(path).map_err(|e| {
        CudaError::InvalidInput(format!("create {}: {e}", path.display()))
    })?;
    writeln!(
        f,
        "precond,pcg_1g_iters,pcg_1g_median_ms,pcg_1g_eff_bw_gbs,spx33g_cmfd_cycles,spx33g_pcg_iters,spx33g_total_s,spx33g_fine_pcg_s,spx33g_eff_bw_gbs,spx33g_peak_vram_mib,keff,dk_vs_f64_pcm"
    )
    .map_err(|e| CudaError::InvalidInput(format!("write hdr {}: {e}", path.display())))?;
    for r in rows {
        writeln!(
            f,
            "{},{:.2},{:.6},{:.2},{},{},{:.6},{:.6},{:.2},{:.2},{:.10},{:.6}",
            clean_csv_field(&r.precond),
            r.pcg_1g_iters,
            r.pcg_1g_median_ms,
            r.pcg_1g_eff_bw_gbs,
            r.spx33g_cmfd_cycles,
            r.spx33g_pcg_iters,
            r.spx33g_total_s,
            r.spx33g_fine_pcg_s,
            r.spx33g_eff_bw_gbs,
            r.spx33g_peak_vram_mib,
            r.keff,
            r.dk_vs_f64_pcm,
        )
        .map_err(|e| {
            CudaError::InvalidInput(format!("write row {}: {e}", path.display()))
        })?;
    }
    Ok(())
}

/// Formats a compact side-by-side summary table for `f32` vs. `f64` preconditioner ablation.
#[must_use]
pub fn format_precond_ablation_summary(rows: &[PrecondAblationRow]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "\nPreconditioner Ablation (f32 vs. f64 block-Jacobi):");
    let _ = writeln!(
        out,
        "{:<7} {:>8} {:>10} {:>10} {:>7} {:>9} {:>9} {:>9} {:>10} {:>11} {:>10}",
        "Precond",
        "1G_It",
        "1G_Med(ms)",
        "1G_BW",
        "Cycles",
        "33G_It",
        "33G_Tot(s)",
        "33G_BW",
        "VRAM(MiB)",
        "keff",
        "dk(pcm)"
    );
    for r in rows {
        let _ = writeln!(
            out,
            "{:<7} {:>8.2} {:>10.3} {:>10.1} {:>7} {:>9} {:>9.4} {:>9.1} {:>10.1} {:>11.7} {:>+10.4}",
            r.precond,
            r.pcg_1g_iters,
            r.pcg_1g_median_ms,
            r.pcg_1g_eff_bw_gbs,
            r.spx33g_cmfd_cycles,
            r.spx33g_pcg_iters,
            r.spx33g_total_s,
            r.spx33g_eff_bw_gbs,
            r.spx33g_peak_vram_mib,
            r.keff,
            r.dk_vs_f64_pcm,
        );
    }
    out
}

/// Formats a compact human-readable report (`gpu_bench_summary.txt`) for CLI stdout/file export.
#[must_use]
pub fn format_gpu_bench_summary(
    device_label: &str,
    spec: &GpuPeakSpec,
    rows: &[GpuKernelBenchRow],
    stages: &[GpuStageBreakdownRow],
    compare: Option<&[GpuBenchCompareRow]>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Atome GPU Performance Profiler (Dev/Tuning — export/gpu_bench only)"
    );
    let _ = writeln!(
        out,
        "Device: {device_label} | Peak BW: {:.1} GB/s ({}) | Gates: M10_33G <= {:.2}s, VRAM <= {:.0} MiB, M8c >= {:.0}% BW",
        spec.peak_bw_gbps,
        spec.bw_source,
        spec.m10_sp3_33g_limit_s,
        spec.m10_vram_limit_mib,
        spec.m8c_bw_eff_target_pct
    );
    let _ = writeln!(
        out,
        "{:<18} {:<18} {:>4} {:>9} {:>9} {:>9} {:>8} {:>7} {:>8}  {:<14} {:<4}",
        "Kernel",
        "Scale",
        "B",
        "Min(ms)",
        "Med(ms)",
        "p95(ms)",
        "BW(GB/s)",
        "%Peak",
        "VRAM",
        "Gate",
        "Stat"
    );
    for r in rows {
        let _ = writeln!(
            out,
            "{:<18} {:<18} {:>4} {:>9.3} {:>9.3} {:>9.3} {:>8.2} {:>6.2}% {:>8.1}  {:<14} {:<4}",
            r.kernel,
            r.scale,
            r.batch_size,
            r.stats.min_ms,
            r.stats.median_ms,
            r.stats.p95_ms,
            r.bw_gbps,
            r.bw_eff_pct,
            r.vram_mib,
            r.gate_target,
            r.gate_status
        );
    }
    if !stages.is_empty() {
        let _ = writeln!(out, "\n33G 1G-odCMFD Stage Attribution (220,560 x 33G):");
        let _ = writeln!(
            out,
            "{:<18} {:>10} {:>8}  Notes",
            "Stage", "Wall(s)", "%Total"
        );
        for s in stages {
            let _ = writeln!(
                out,
                "{:<18} {:>10.4} {:>7.2}%  {}",
                s.stage, s.wall_s, s.pct_of_total, s.notes
            );
        }
    }
    if let Some(diffs) = compare
        && !diffs.is_empty()
    {
        let _ = writeln!(out, "\nVS BASELINE:");
        let _ = writeln!(
            out,
            "{:<18} {:>10} {:>10} {:>9} {:>9} {:>9}",
            "Kernel", "Base(ms)", "Cur(ms)", "Speedup", "d%Peak", "dVRAM(MiB)"
        );
        for d in diffs {
            let _ = writeln!(
                out,
                "{:<18} {:>10.3} {:>10.3} {:>8.2}x {:>+8.2}% {:>+10.1}",
                d.kernel,
                d.base_median_ms,
                d.cur_median_ms,
                d.speedup,
                d.delta_bw_eff_pct,
                d.delta_vram_mib
            );
        }
    }
    out
}

/// Queries device peak memory bandwidth `[GB/s]` and roadmap gate thresholds on live hardware.
#[cfg(feature = "cuda")]
#[must_use]
pub fn query_device_peak_spec(rt: &crate::context::CudaRuntime) -> GpuPeakSpec {
    if let Some(peak_bw_gbps) = lookup_known_peak_bw_gbps(&rt.info.name, rt.info.arch) {
        return GpuPeakSpec {
            peak_bw_gbps,
            bw_source: "known_table",
            ..GpuPeakSpec::default()
        };
    }
    let clock_khz = rt
        .context()
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
        .unwrap_or(0);
    let bus_bits = rt
        .context()
        .attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
        )
        .unwrap_or(0);
    if clock_khz > 0 && bus_bits > 0 {
        // DDR effective rate is 2 transfers/cycle; `kHz * (bits/8) / 1e6` yields `GB/s`.
        let bw = f64::from(clock_khz) * 2.0 * (f64::from(bus_bits) / 8.0) / 1.0e6;
        if bw.is_finite() && bw > 0.0 {
            return GpuPeakSpec {
                peak_bw_gbps: bw,
                bw_source: "cuda_driver_attr",
                ..GpuPeakSpec::default()
            };
        }
    }
    GpuPeakSpec::default()
}

/// Samples current resident CUDA memory usage `[MiB]` via `mem_get_info`.
#[cfg(feature = "cuda")]
#[must_use]
pub fn sample_used_vram_mib(rt: &crate::context::CudaRuntime) -> f64 {
    rt.context().mem_get_info().map_or(0.0, |(free, total)| {
        usize_to_f64(total.saturating_sub(free)) / (1024.0 * 1024.0)
    })
}

/// Measures `iters` runs of closure `f` on `stream` after `warmup` runs using `CU_EVENT_DEFAULT`
/// CUDA timing events (`CU_EVENT_DISABLE_TIMING` is avoided).
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] if `iters == 0`, CUDA event calls fail, or `f` errors.
#[cfg(feature = "cuda")]
pub fn time_cuda_events<F>(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<Vec<f64>, CudaError>
where
    F: FnMut() -> Result<(), CudaError>,
{
    if iters == 0 {
        return Err(CudaError::InvalidInput(
            "time_cuda_events requires iters >= 1".to_owned(),
        ));
    }
    for _ in 0..warmup {
        f()?;
    }
    stream
        .synchronize()
        .map_err(|e| CudaError::InvalidInput(format!("bench warmup sync: {e:?}")))?;
    let mut out = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ev_start = stream
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|e| CudaError::InvalidInput(format!("bench record start: {e:?}")))?;
        f()?;
        let ev_end = stream
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|e| CudaError::InvalidInput(format!("bench record end: {e:?}")))?;
        ev_end
            .synchronize()
            .map_err(|e| CudaError::InvalidInput(format!("bench sync end: {e:?}")))?;
        let ms = ev_start
            .elapsed_ms(&ev_end)
            .map_err(|e| CudaError::InvalidInput(format!("bench elapsed_ms: {e:?}")))?;
        out.push(f64::from(ms));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_bw_lookup_covers_colab_gpus() {
        assert_eq!(
            lookup_known_peak_bw_gbps("NVIDIA L4", GpuArch { major: 8, minor: 9 }),
            Some(300.0)
        );
        assert_eq!(
            lookup_known_peak_bw_gbps(
                "NVIDIA A100-SXM4-80GB",
                GpuArch { major: 8, minor: 0 }
            ),
            Some(2039.0)
        );
        assert_eq!(
            lookup_known_peak_bw_gbps(
                "NVIDIA RTX PRO 6000 Blackwell",
                GpuArch::BLACKWELL_RTX
            ),
            Some(1792.0)
        );
        assert_eq!(
            lookup_known_peak_bw_gbps(
                "NVIDIA H100 80GB HBM3 SXM",
                GpuArch { major: 9, minor: 0 }
            ),
            Some(3350.0)
        );
        assert_eq!(
            lookup_known_peak_bw_gbps("Tesla T4", GpuArch { major: 7, minor: 5 }),
            Some(320.0)
        );
    }

    #[test]
    fn timing_stats_and_csv_roundtrip_and_compare() {
        let spec = GpuPeakSpec {
            peak_bw_gbps: 2039.0,
            bw_source: "known_table",
            ..GpuPeakSpec::default()
        };
        let base_row = GpuKernelBenchRow::from_samples(
            "spmv_bsr",
            "220560cells",
            1,
            &[4.2, 4.0, 4.1, 4.3, 4.0],
            80_000_000,
            &spec,
            1024.0,
            ">=65% peak",
            Some(false),
        )
        .expect("base row");
        assert!((base_row.stats.median_ms - 4.1).abs() < 1.0e-12);
        let fast_row = GpuKernelBenchRow::from_samples(
            "spmv_bsr",
            "220560cells",
            1,
            &[2.0, 2.05, 2.1],
            80_000_000,
            &spec,
            960.0,
            ">=65% peak",
            Some(false),
        )
        .expect("fast row");

        let dir = std::env::temp_dir()
            .join(format!("atome_gpu_bench_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let csv_path = dir.join("gpu_micro_bench.csv");
        write_micro_bench_csv(&csv_path, std::slice::from_ref(&base_row))
            .expect("write csv");
        let loaded = read_micro_bench_csv(&csv_path).expect("read csv");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].kernel, base_row.kernel);
        assert_eq!(loaded[0].scale, base_row.scale);
        assert_eq!(loaded[0].batch_size, base_row.batch_size);
        assert_eq!(loaded[0].stats, base_row.stats);
        assert_eq!(loaded[0].bytes_per_iter, base_row.bytes_per_iter);
        assert!((loaded[0].bw_gbps - base_row.bw_gbps).abs() < 1.0e-3);
        assert!((loaded[0].bw_eff_pct - base_row.bw_eff_pct).abs() < 1.0e-2);
        assert!((loaded[0].vram_mib - base_row.vram_mib).abs() < 1.0e-2);
        assert_eq!(loaded[0].gate_status, base_row.gate_status);

        let cmp = compare_bench_rows(&loaded, std::slice::from_ref(&fast_row));
        assert_eq!(cmp.len(), 1);
        assert!((cmp[0].speedup - 2.0).abs() < 1.0e-9);
        assert!(cmp[0].delta_bw_eff_pct > 0.0);
        assert!((cmp[0].delta_vram_mib - (-64.0)).abs() < 1.0e-9);

        let stages = stage_rows_from_spx33g(&GpuCmfdStageProfile {
            setup_upload_s: 1.0,
            h2d_s: 2.0,
            gpu_fine_pcg_s: 15.0,
            d2h_s: 2.0,
            host_cmfd_coarse_s: 40.0,
            total_s: 60.0,
            cmfd_cycles: 43,
            fine_sweeps: 46,
            keff: 0.981_640_69,
            bytes_moved: 500_000_000,
            peak_vram_mib: 3053.94,
            resident: false,
            device_coarse_s: 0.0,
            total_pcg_iters: 1200,
            device_bytes: 500_000_000,
        });
        let sum_pct: f64 = stages
            .iter()
            .filter(|s| s.stage != "total")
            .map(|s| s.pct_of_total)
            .sum();
        assert!((sum_pct - 100.0).abs() < 1.0e-6);

        let summary = format_gpu_bench_summary(
            "NVIDIA A100-SXM4-80GB sm_80",
            &spec,
            &[fast_row],
            &stages,
            Some(&cmp),
        );
        assert!(
            summary.contains("VS BASELINE")
                && (summary.contains("PASS") || summary.contains("FAIL"))
        );
        assert!(summary.contains("host_cmfd_coarse"));
        let _ = fs::remove_dir_all(&dir);
    }
}
