// SPDX-License-Identifier: MIT

//! Feature-isolated host hardware and runtime telemetry detection (`macos-tools` vs. `cuda`).
//!
//! Probes CPU model, logical core count, RAM size, platform label, and (under `cuda`) `nvidia-smi`
//! metadata; `ATOME_*` environment variables override auto-detected fields for CI/Colab runs.

use std::path::Path;
use std::time::Duration;

use atome_viz::telemetry::RunMetadataRow;

// - structures section                                                               - //
/// Detected host CPU, memory, platform, and optional GPU telemetry fields.
#[derive(Clone, Debug)]
pub(crate) struct HostHardware {
    pub(crate) platform: String,
    pub(crate) cpu_model: String,
    pub(crate) cpu_cores: usize,
    pub(crate) ram_gib: f64,
    pub(crate) gpu_model: String,
    pub(crate) compute_backend: String,
    pub(crate) build_profile: String,
    pub(crate) gpu_arch: Option<String>,
    pub(crate) driver_version: Option<String>,
    pub(crate) cuda_version: Option<String>,
    pub(crate) ecc_enabled: Option<bool>,
}

impl HostHardware {
    // functions
    /// Converts detected hardware fields and a stage wall time into a `RunMetadataRow` (`wall_time_ms` in `[ms]`).
    pub(crate) fn to_metadata_row(
        &self,
        sim_name: &str,
        solve_dur: Duration,
    ) -> RunMetadataRow {
        RunMetadataRow {
            sim_name: sim_name.to_string(),
            platform: self.platform.clone(),
            cpu_model: self.cpu_model.clone(),
            cpu_cores: self.cpu_cores,
            ram_gib: self.ram_gib,
            gpu_model: self.gpu_model.clone(),
            compute_backend: self.compute_backend.clone(),
            build_profile: self.build_profile.clone(),
            wall_time_ms: solve_dur.as_secs_f64() * 1.0e3,
            gpu_arch: self.gpu_arch.clone(),
            driver_version: self.driver_version.clone(),
            cuda_version: self.cuda_version.clone(),
            ecc_enabled: self.ecc_enabled,
            peak_vram_mib: None,
            kernel_mem_bw_gbps: None,
            energy_joules: None,
            oracle_dk_eff_pcm: None,
            oracle_pin_rel_err: None,
            pcie_xfer_mib: None,
            pcie_bw_gbps: None,
        }
    }
}

// - functions section                                                                - //
/// Reads an environment variable, returning `None` if unset or whitespace-only.
fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Runs `prog` with `args` and returns trimmed stdout if it exits successfully and non-empty.
#[cfg(any(all(feature = "macos-tools", target_os = "macos"), feature = "cuda"))]
fn run_capture_stdout(prog: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Queries macOS CPU brand string and total physical RAM `[GiB]` via `sysctl`.
#[cfg(all(feature = "macos-tools", target_os = "macos"))]
fn detect_cpu_and_ram(arch: &str) -> (String, f64) {
    let cpu = run_capture_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
        .unwrap_or_else(|| format!("Apple ({arch})"));
    let ram = run_capture_stdout("sysctl", &["-n", "hw.memsize"])
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(0.0, |b| {
            atome_kernel::cast::u64_to_f64(b) / (1024.0 * 1024.0 * 1024.0)
        });
    (cpu, ram)
}

/// Parses Linux CPU model and `MemTotal` RAM `[GiB]` from `/proc/cpuinfo` and `/proc/meminfo`.
#[cfg(all(
    not(all(feature = "macos-tools", target_os = "macos")),
    target_os = "linux"
))]
fn detect_cpu_and_ram(arch: &str) -> (String, f64) {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.trim() == "model name" || k.trim() == "Hardware" {
                    let name = v.trim().to_string();
                    if name.is_empty() { None } else { Some(name) }
                } else {
                    None
                }
            })
        })
        .unwrap_or_else(|| arch.to_string());
    let ram = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                let rest = line.strip_prefix("MemTotal:")?;
                let kb_str = rest.split_whitespace().next()?;
                kb_str.parse::<f64>().ok().map(|kb| kb / (1024.0 * 1024.0))
            })
        })
        .unwrap_or(0.0);
    (cpu, ram)
}

/// Fallback CPU label and zero RAM `[GiB]` for platforms without `sysctl` or `/proc` probes.
#[cfg(not(any(all(feature = "macos-tools", target_os = "macos"), target_os = "linux")))]
fn detect_cpu_and_ram(arch: &str) -> (String, f64) {
    (format!("{} ({arch})", std::env::consts::OS), 0.0)
}

/// Converts a CUDA compute capability string (e.g. `"12.0"`) into an `sm_XX` architecture tag.
#[cfg(feature = "cuda")]
fn compute_cap_to_sm(cap: &str) -> Option<String> {
    let (maj, min) = cap.trim().split_once('.')?;
    let maj_n = maj.trim().parse::<u32>().ok()?;
    let min_n = min.trim().parse::<u32>().ok()?;
    Some(format!("sm_{maj_n}{min_n}"))
}

/// Extracts the CUDA runtime version token following `"CUDA Version:"` in `nvidia-smi` output.
#[cfg(feature = "cuda")]
fn parse_cuda_version_from_smi(out: &str) -> Option<String> {
    let idx = out.find("CUDA Version:")?;
    let rest = &out[idx + "CUDA Version:".len()..];
    let ver = rest.split_whitespace().next()?.trim();
    if ver.is_empty() {
        None
    } else {
        Some(ver.to_string())
    }
}

// - structures section                                                               - //
/// Optional GPU fields gathered by shelling out to `nvidia-smi`.
#[cfg(feature = "cuda")]
struct CudaHostProbe {
    gpu_model: Option<String>,
    gpu_arch: Option<String>,
    driver_version: Option<String>,
    cuda_version: Option<String>,
    ecc_enabled: Option<bool>,
}

// - functions section                                                                - //
/// Queries GPU name/memory, compute capability, driver version, ECC state, and CUDA version via `nvidia-smi`.
#[cfg(feature = "cuda")]
fn probe_cuda_host() -> CudaHostProbe {
    let gpu_model = run_capture_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    )
    .map(|out| {
        out.lines()
            .filter_map(|line| {
                let (name, mem_mb) = line.split_once(',')?;
                let name = name.trim();
                let mb = mem_mb.trim().parse::<f64>().unwrap_or(0.0);
                if mb > 0.0 {
                    Some(format!("{name} ({:.0} GiB)", mb / 1024.0))
                } else {
                    Some(name.to_string())
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    })
    .filter(|s| !s.is_empty());
    let smi_details = run_capture_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=compute_cap,driver_version,ecc.mode.current",
            "--format=csv,noheader,nounits",
        ],
    );
    let first_row = smi_details.as_deref().and_then(|s| s.lines().next());
    let mut parts = first_row.into_iter().flat_map(|r| r.split(','));
    let gpu_arch = parts.next().and_then(compute_cap_to_sm);
    let driver_version = parts
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let ecc_enabled = parts.next().and_then(|s| match s.trim() {
        "Enabled" | "1" | "true" => Some(true),
        "Disabled" | "0" | "false" => Some(false),
        _ => None,
    });
    let cuda_version = run_capture_stdout("nvidia-smi", &[])
        .as_deref()
        .and_then(parse_cuda_version_from_smi);
    CudaHostProbe {
        gpu_model,
        gpu_arch,
        driver_version,
        cuda_version,
        ecc_enabled,
    }
}

/// Detects host hardware and active compute backend, applying `ATOME_*` env overrides when set.
pub(crate) fn detect_host_hardware() -> HostHardware {
    let arch = std::env::consts::ARCH;
    let is_colab = std::env::var_os("COLAB_RELEASE_TAG").is_some()
        || std::env::var_os("COLAB_GPU").is_some()
        || Path::new("/content").exists();
    let platform = non_empty_env("ATOME_HW_PLATFORM").unwrap_or_else(|| {
        if is_colab {
            format!("Google Colab (Linux {arch})")
        } else {
            match std::env::consts::OS {
                "macos" => format!("Local macOS ({arch})"),
                "linux" => format!("Local Linux ({arch})"),
                other => format!("Local {other} ({arch})"),
            }
        }
    });
    let cpu_cores = std::thread::available_parallelism().map_or(1, usize::from);
    let (cpu_model, ram_gib) = detect_cpu_and_ram(arch);

    #[cfg(feature = "cuda")]
    let probe = probe_cuda_host();
    #[cfg(not(feature = "cuda"))]
    let (probe_model, probe_arch, probe_driver, probe_cuda, probe_ecc) =
        (None, None, None, None, None);
    #[cfg(feature = "cuda")]
    let (probe_model, probe_arch, probe_driver, probe_cuda, probe_ecc) = (
        probe.gpu_model,
        probe.gpu_arch,
        probe.driver_version,
        probe.cuda_version,
        probe.ecc_enabled,
    );

    let gpu_model = non_empty_env("ATOME_GPU_MODEL")
        .or(probe_model)
        .unwrap_or_else(|| "None (CPU-only)".to_string());
    let gpu_arch = non_empty_env("ATOME_GPU_ARCH").or(probe_arch);
    let driver_version = non_empty_env("ATOME_DRIVER_VERSION").or(probe_driver);
    let cuda_version = non_empty_env("ATOME_CUDA_VERSION").or(probe_cuda);
    let ecc_enabled = non_empty_env("ATOME_ECC_ENABLED")
        .and_then(|s| match s.as_str() {
            "1" | "true" | "Enabled" => Some(true),
            "0" | "false" | "Disabled" => Some(false),
            _ => None,
        })
        .or(probe_ecc);

    let default_backend = if cfg!(feature = "cuda") && gpu_arch.is_some() {
        "CUDA (Blackwell/cudarc FP64)".to_string()
    } else {
        "CPU (Rust FP64 + rayon)".to_string()
    };
    let compute_backend = non_empty_env("ATOME_BACKEND").unwrap_or(default_backend);
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
    .to_string();

    HostHardware {
        platform,
        cpu_model,
        cpu_cores,
        ram_gib,
        gpu_model,
        compute_backend,
        build_profile,
        gpu_arch,
        driver_version,
        cuda_version,
        ecc_enabled,
    }
}
