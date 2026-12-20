// SPDX-License-Identifier: MIT

//! Synchronized 1D scalar telemetry (`timeseries.csv`), steady-state eigenvalue/kinetics summary
//! (`kinetics.csv`), and hardware/runtime provenance (`run_meta.csv`) CSV writers.
//!
//! All numeric fields are validated for finiteness (and non-negativity where physically required)
//! before creating or writing files. Missing optional cells serialize as empty fields in
//! `timeseries.csv` and as `"N/A"` in `run_meta.csv`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::VizError;

// - structures section                                                               - //

/// One global core telemetry sample per steady, burnup, or transient step.
///
/// Thermal-hydraulics and control-rod columns use `Option<f64>` so uncoupled neutronics/burnup
/// workflows before Milestone 5 write empty CSV fields instead of placeholder constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TelemetryRow {
    /// Simulation timestamp `[s]`.
    pub t_s: f64,
    /// Core effective multiplication factor `k_eff`.
    pub k_eff: f64,
    /// Core reactivity `[pcm]`.
    pub rho_pcm: f64,
    /// Normalized reactor power relative to nominal rating.
    pub power_rel: f64,
    /// Peak fuel temperature `[K]` when coupled to thermal-hydraulics.
    pub t_fuel_max_k: Option<f64>,
    /// Peak cladding temperature `[K]` when coupled to thermal-hydraulics.
    pub t_clad_max_k: Option<f64>,
    /// Peak coolant outlet temperature `[K]` when coupled to thermal-hydraulics.
    pub t_na_max_k: Option<f64>,
    /// Minimum boiling subcooling margin `[K]` when coupled to thermal-hydraulics.
    pub min_boil_margin_k: Option<f64>,
    /// Control-rod bank insertion `[cm]` when active.
    pub z_cr_cm: Option<f64>,
}

/// Streaming CSV writer for synchronized scalar reactor telemetry.
pub struct TelemetryWriter {
    writer: BufWriter<File>,
}

impl TelemetryWriter {
    // constructors
    /// Create `path` and write the canonical Atome telemetry CSV header.
    ///
    /// # Errors
    /// Returns `VizError::Io` if creating parent directories or opening/writing the CSV fails.
    pub fn create(path: impl AsRef<Path>) -> Result<Self, VizError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(
            writer,
            "t_s,k_eff,rho_pcm,power_rel,t_fuel_max_k,t_clad_max_k,t_na_max_k,min_boil_margin_k,z_cr_cm"
        )?;
        Ok(Self { writer })
    }

    /// Append one telemetry sample row after verifying finiteness (empty cells for `None` options).
    ///
    /// # Errors
    /// Returns `VizError::InvalidData` if any field is non-finite or `VizError::Io` on write failure.
    pub fn write_row(&mut self, row: &TelemetryRow) -> Result<(), VizError> {
        let req = [row.t_s, row.k_eff, row.rho_pcm, row.power_rel];
        let opt = [
            row.t_fuel_max_k,
            row.t_clad_max_k,
            row.t_na_max_k,
            row.min_boil_margin_k,
            row.z_cr_cm,
        ];
        if req.iter().any(|&v| !v.is_finite())
            || opt.iter().flatten().any(|&v| !v.is_finite())
        {
            return Err(VizError::InvalidData(
                "TelemetryRow contains non-finite value".to_owned(),
            ));
        }
        let fmt_opt = |v: Option<f64>| match v {
            Some(x) => format!("{x:.12e}"),
            None => String::new(),
        };
        writeln!(
            self.writer,
            "{:.12e},{:.12e},{:.12e},{:.12e},{},{},{},{},{}",
            row.t_s,
            row.k_eff,
            row.rho_pcm,
            row.power_rel,
            fmt_opt(row.t_fuel_max_k),
            fmt_opt(row.t_clad_max_k),
            fmt_opt(row.t_na_max_k),
            fmt_opt(row.min_boil_margin_k),
            fmt_opt(row.z_cr_cm),
        )?;
        Ok(())
    }

    /// Flush buffered output to disk.
    ///
    /// # Errors
    /// Returns `VizError::Io` if flushing the buffered writer fails.
    pub fn flush(&mut self) -> Result<(), VizError> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Summary CSV row emitted by steady-state eigenvalue/kinetics runs (`kinetics.csv`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticsCsvRow {
    /// Forward eigenvalue `k_eff`.
    pub k_fwd: f64,
    /// Discrete adjoint eigenvalue `k_eff^+`.
    pub k_adj: f64,
    /// Forward/adjoint discrepancy `[pcm]`.
    pub delta_k_pcm: f64,
    /// Effective delayed neutron fraction `[pcm]`.
    pub beta_eff_pcm: f64,
    /// Prompt neutron generation time `[s]`.
    pub lambda_gen_s: f64,
    /// Normalized total core fission thermal power `[W]`.
    pub total_power_w: f64,
}

/// Write a single validated `kinetics.csv` summary file.
///
/// # Errors
/// Returns `VizError::InvalidData` on non-finite kinetics fields or `VizError::Io` on write failure.
pub fn write_kinetics_csv(path: &Path, row: &KineticsCsvRow) -> Result<(), VizError> {
    let vals = [
        row.k_fwd,
        row.k_adj,
        row.delta_k_pcm,
        row.beta_eff_pcm,
        row.lambda_gen_s,
        row.total_power_w,
    ];
    if vals.iter().any(|&v| !v.is_finite()) {
        return Err(VizError::InvalidData(
            "KineticsCsvRow contains non-finite value".to_owned(),
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "k_fwd,k_adj,delta_k_pcm,beta_eff_pcm,lambda_gen_s,total_power_w"
    )?;
    writeln!(
        writer,
        "{:.15},{:.15},{:.6e},{:.6},{:.9e},{:.6e}",
        row.k_fwd,
        row.k_adj,
        row.delta_k_pcm,
        row.beta_eff_pcm,
        row.lambda_gen_s,
        row.total_power_w
    )?;
    writer.flush()?;
    Ok(())
}

/// Hardware & execution provenance record (`run_meta.csv`) emitted alongside simulation outputs
/// for both local workstation (e.g. Apple Silicon CPU) and cloud GPU (e.g. Google Colab NVIDIA
/// Blackwell RTX) runs.
#[derive(Clone, Debug, PartialEq)]
pub struct RunMetadataRow {
    /// Simulation or demo command identifier.
    pub sim_name: String,
    /// Host operating system / cloud runtime description.
    pub platform: String,
    /// Host processor model string.
    pub cpu_model: String,
    /// Logical CPU thread count available.
    pub cpu_cores: usize,
    /// System memory `[GiB]`.
    pub ram_gib: f64,
    /// Detected accelerator GPU model (or `"None (CPU-only)"`).
    pub gpu_model: String,
    /// Active compute backend label.
    pub compute_backend: String,
    /// Binary optimization profile (`debug` vs. `release`).
    pub build_profile: String,
    /// Measured solver wall time `[ms]`.
    pub wall_time_ms: f64,
    /// Target GPU compute capability architecture tag (e.g. `"sm_120"`), or `None` on CPU runs.
    pub gpu_arch: Option<String>,
    /// Host NVIDIA driver version string, or `None` on CPU runs.
    pub driver_version: Option<String>,
    /// Host CUDA runtime/driver toolkit version string, or `None` on CPU runs.
    pub cuda_version: Option<String>,
    /// Device ECC memory status (`true`/`false`), or `None` on CPU runs.
    pub ecc_enabled: Option<bool>,
    /// Peak resident device memory `[MiB]`, or `None` on CPU runs.
    pub peak_vram_mib: Option<f64>,
    /// Sustained on-device kernel memory bandwidth `[GB/s]`, or `None` on CPU / unmeasured runs.
    pub kernel_mem_bw_gbps: Option<f64>,
    /// Measured GPU package energy `[J]` via NVML, or `None` on CPU runs.
    pub energy_joules: Option<f64>,
    /// GPU vs. CPU-oracle `k_eff` discrepancy `[pcm]`, or `None` on CPU runs.
    pub oracle_dk_eff_pcm: Option<f64>,
    /// GPU vs. CPU-oracle pin-power max relative error, or `None` on CPU runs.
    pub oracle_pin_rel_err: Option<f64>,
    /// Total host-device `PCIe` transfer volume `[MiB]`, or `None` on CPU runs.
    pub pcie_xfer_mib: Option<f64>,
    /// Host-device `PCIe` transfer rate over the solver window `[GB/s]`, or `None` on CPU runs.
    pub pcie_bw_gbps: Option<f64>,
}

/// Quotes and doubles internal quotes per RFC 4180 when `field` contains `,`, `"`, `\n`, or `\r`.
fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        let escaped = field.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        field.to_string()
    }
}

/// Rejects `Some(v)` when `v` is non-finite or violates `non_negative`.
fn validate_opt_f64(
    val: Option<f64>,
    non_negative: bool,
    name: &str,
) -> Result<(), VizError> {
    if let Some(v) = val
        && (!v.is_finite() || (non_negative && v < 0.0))
    {
        return Err(VizError::InvalidData(format!(
            "RunMetadataRow {name} must be finite{}",
            if non_negative { " and >= 0" } else { "" }
        )));
    }
    Ok(())
}

/// Formats an optional string with RFC 4180 escaping, or `"N/A"` when absent.
fn fmt_opt_str(val: Option<&str>) -> String {
    val.map_or_else(|| "N/A".to_owned(), csv_escape)
}

/// Formats an optional boolean as `"true"`, `"false"`, or `"N/A"`.
fn fmt_opt_bool(val: Option<bool>) -> &'static str {
    match val {
        Some(true) => "true",
        Some(false) => "false",
        None => "N/A",
    }
}

/// Formats an optional `f64` in scientific notation with `prec` decimals, or `"N/A"`.
fn fmt_opt_sci(val: Option<f64>, prec: usize) -> String {
    val.map_or_else(|| "N/A".to_owned(), |v| format!("{v:.prec$e}"))
}

/// Write a single validated `run_meta.csv` hardware and runtime provenance file.
///
/// # Errors
/// Returns `VizError::InvalidData` if memory, timing, or GPU telemetry metrics are invalid, or
/// `VizError::Io` on write failure.
pub fn write_run_metadata_csv(path: &Path, row: &RunMetadataRow) -> Result<(), VizError> {
    if !row.ram_gib.is_finite()
        || row.ram_gib < 0.0
        || !row.wall_time_ms.is_finite()
        || row.wall_time_ms < 0.0
    {
        return Err(VizError::InvalidData(
            "RunMetadataRow ram_gib and wall_time_ms must be finite and >= 0".to_owned(),
        ));
    }
    validate_opt_f64(row.peak_vram_mib, true, "peak_vram_mib")?;
    validate_opt_f64(row.kernel_mem_bw_gbps, true, "kernel_mem_bw_gbps")?;
    validate_opt_f64(row.energy_joules, true, "energy_joules")?;
    validate_opt_f64(row.oracle_dk_eff_pcm, false, "oracle_dk_eff_pcm")?;
    validate_opt_f64(row.oracle_pin_rel_err, true, "oracle_pin_rel_err")?;
    validate_opt_f64(row.pcie_xfer_mib, true, "pcie_xfer_mib")?;
    validate_opt_f64(row.pcie_bw_gbps, true, "pcie_bw_gbps")?;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(
        writer,
        "sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms,gpu_arch,driver_version,cuda_version,ecc_enabled,peak_vram_mib,kernel_mem_bw_gbps,energy_joules,oracle_dk_eff_pcm,oracle_pin_rel_err,pcie_xfer_mib,pcie_bw_gbps"
    )?;
    writeln!(
        writer,
        "{},{},{},{},{:.2},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{}",
        csv_escape(&row.sim_name),
        csv_escape(&row.platform),
        csv_escape(&row.cpu_model),
        row.cpu_cores,
        row.ram_gib,
        csv_escape(&row.gpu_model),
        csv_escape(&row.compute_backend),
        csv_escape(&row.build_profile),
        row.wall_time_ms,
        fmt_opt_str(row.gpu_arch.as_deref()),
        fmt_opt_str(row.driver_version.as_deref()),
        fmt_opt_str(row.cuda_version.as_deref()),
        fmt_opt_bool(row.ecc_enabled),
        row.peak_vram_mib
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}")),
        row.kernel_mem_bw_gbps
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}")),
        row.energy_joules
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}")),
        fmt_opt_sci(row.oracle_dk_eff_pcm, 4),
        fmt_opt_sci(row.oracle_pin_rel_err, 4),
        row.pcie_xfer_mib
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}")),
        row.pcie_bw_gbps
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.3}")),
    )?;
    writer.flush()?;
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_csv_smoke() {
        let dir = crate::unique_temp_dir("telemetry");
        let csv_path = dir.join("timeseries.csv");

        let mut writer = TelemetryWriter::create(&csv_path).expect("create csv");
        writer
            .write_row(&TelemetryRow {
                t_s: 0.0,
                k_eff: 1.0,
                rho_pcm: 0.0,
                power_rel: 1.0,
                t_fuel_max_k: Some(2150.0),
                t_clad_max_k: Some(890.0),
                t_na_max_k: Some(820.0),
                min_boil_margin_k: Some(340.0),
                z_cr_cm: Some(100.0),
            })
            .expect("row 0");
        writer
            .write_row(&TelemetryRow {
                t_s: 0.1,
                k_eff: 1.001,
                rho_pcm: 100.0,
                power_rel: 1.25,
                t_fuel_max_k: None,
                t_clad_max_k: None,
                t_na_max_k: None,
                min_boil_margin_k: None,
                z_cr_cm: None,
            })
            .expect("row 1");
        writer.flush().expect("flush");

        let contents = fs::read_to_string(&csv_path).expect("read csv");
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("t_s,k_eff,rho_pcm,power_rel"));
        assert!(lines[2].ends_with(",,,,,"));

        assert!(
            writer
                .write_row(&TelemetryRow {
                    t_s: f64::NAN,
                    k_eff: 1.0,
                    rho_pcm: 0.0,
                    power_rel: 1.0,
                    t_fuel_max_k: Some(2150.0),
                    t_clad_max_k: Some(890.0),
                    t_na_max_k: Some(820.0),
                    min_boil_margin_k: Some(340.0),
                    z_cr_cm: Some(100.0),
                })
                .is_err()
        );
        assert!(
            writer
                .write_row(&TelemetryRow {
                    t_s: 0.2,
                    k_eff: 1.0,
                    rho_pcm: 0.0,
                    power_rel: 1.0,
                    t_fuel_max_k: Some(f64::NAN),
                    t_clad_max_k: None,
                    t_na_max_k: None,
                    min_boil_margin_k: None,
                    z_cr_cm: None,
                })
                .is_err()
        );

        verify_kinetics_and_meta_csv(&dir);
        fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    fn verify_kinetics_and_meta_csv(dir: &Path) {
        let kin_path = dir.join("kinetics.csv");
        write_kinetics_csv(
            &kin_path,
            &KineticsCsvRow {
                k_fwd: 1.001,
                k_adj: 1.001,
                delta_k_pcm: 0.0,
                beta_eff_pcm: 370.0,
                lambda_gen_s: 4.9e-7,
                total_power_w: 3.0e9,
            },
        )
        .expect("write kinetics csv");
        assert!(
            fs::read_to_string(&kin_path)
                .unwrap()
                .contains("k_fwd,k_adj")
        );

        let meta_path = dir.join("run_meta.csv");
        write_run_metadata_csv(
            &meta_path,
            &RunMetadataRow {
                sim_name: "eigen_demo".to_owned(),
                platform: "Google Colab (Linux x86_64)".to_owned(),
                cpu_model: "Intel Xeon".to_owned(),
                cpu_cores: 12,
                ram_gib: 167.0,
                gpu_model: "NVIDIA RTX PRO 6000 Blackwell, 96 GiB".to_owned(),
                compute_backend: "CUDA FP64".to_owned(),
                build_profile: "release".to_owned(),
                wall_time_ms: 12.345,
                gpu_arch: Some("sm_120".to_owned()),
                driver_version: Some("575.51".to_owned()),
                cuda_version: Some("13.4".to_owned()),
                ecc_enabled: Some(true),
                peak_vram_mib: Some(4120.50),
                kernel_mem_bw_gbps: Some(1180.25),
                energy_joules: Some(3.85),
                oracle_dk_eff_pcm: Some(-1.2e-11),
                oracle_pin_rel_err: Some(2.4e-10),
                pcie_xfer_mib: Some(18.50),
                pcie_bw_gbps: Some(1.571),
            },
        )
        .expect("write run_meta.csv");
        let meta_str = fs::read_to_string(&meta_path).expect("read run_meta.csv");
        let meta_lines: Vec<&str> = meta_str.lines().collect();
        assert_eq!(meta_lines.len(), 2);
        assert_eq!(
            meta_lines[0],
            "sim_name,platform,cpu_model,cpu_cores,ram_gib,gpu_model,compute_backend,build_profile,wall_time_ms,gpu_arch,driver_version,cuda_version,ecc_enabled,peak_vram_mib,kernel_mem_bw_gbps,energy_joules,oracle_dk_eff_pcm,oracle_pin_rel_err,pcie_xfer_mib,pcie_bw_gbps"
        );
        assert!(meta_lines[1].contains("\"NVIDIA RTX PRO 6000 Blackwell, 96 GiB\""));
        assert!(meta_lines[1].contains(",sm_120,575.51,13.4,true,4120.50,1180.25,3.85,"));
        assert!(meta_lines[1].ends_with(",18.50,1.571"));
        verify_cpu_and_invalid_meta_rows(dir);
    }

    fn verify_cpu_and_invalid_meta_rows(dir: &Path) {
        let meta_path = dir.join("run_meta.csv");
        let cpu_meta_path = dir.join("run_meta_cpu.csv");
        write_run_metadata_csv(
            &cpu_meta_path,
            &RunMetadataRow {
                sim_name: "viz_demo".to_owned(),
                platform: "Local macOS (aarch64)".to_owned(),
                cpu_model: "Apple M2".to_owned(),
                cpu_cores: 8,
                ram_gib: 24.0,
                gpu_model: "None (CPU-only)".to_owned(),
                compute_backend: "CPU (Rust FP64 + rayon)".to_owned(),
                build_profile: "release".to_owned(),
                wall_time_ms: 42.0,
                gpu_arch: None,
                driver_version: None,
                cuda_version: None,
                ecc_enabled: None,
                peak_vram_mib: None,
                kernel_mem_bw_gbps: None,
                energy_joules: None,
                oracle_dk_eff_pcm: None,
                oracle_pin_rel_err: None,
                pcie_xfer_mib: None,
                pcie_bw_gbps: None,
            },
        )
        .expect("write cpu run_meta.csv");
        let cpu_str = fs::read_to_string(&cpu_meta_path).expect("read cpu run_meta.csv");
        assert!(
            cpu_str
                .lines()
                .nth(1)
                .unwrap()
                .ends_with(",N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A")
        );

        assert!(
            write_run_metadata_csv(
                &meta_path,
                &RunMetadataRow {
                    sim_name: "bad".to_owned(),
                    platform: "Local".to_owned(),
                    cpu_model: "M2".to_owned(),
                    cpu_cores: 8,
                    ram_gib: f64::NAN,
                    gpu_model: "None".to_owned(),
                    compute_backend: "CPU".to_owned(),
                    build_profile: "debug".to_owned(),
                    wall_time_ms: 1.0,
                    gpu_arch: None,
                    driver_version: None,
                    cuda_version: None,
                    ecc_enabled: None,
                    peak_vram_mib: None,
                    kernel_mem_bw_gbps: None,
                    energy_joules: None,
                    oracle_dk_eff_pcm: None,
                    oracle_pin_rel_err: None,
                    pcie_xfer_mib: None,
                    pcie_bw_gbps: None,
                },
            )
            .is_err()
        );
        assert!(
            write_run_metadata_csv(
                &meta_path,
                &RunMetadataRow {
                    sim_name: "bad".to_owned(),
                    platform: "Local".to_owned(),
                    cpu_model: "M2".to_owned(),
                    cpu_cores: 8,
                    ram_gib: 24.0,
                    gpu_model: "None".to_owned(),
                    compute_backend: "CPU".to_owned(),
                    build_profile: "debug".to_owned(),
                    wall_time_ms: -0.5,
                    gpu_arch: None,
                    driver_version: None,
                    cuda_version: None,
                    ecc_enabled: None,
                    peak_vram_mib: None,
                    kernel_mem_bw_gbps: None,
                    energy_joules: None,
                    oracle_dk_eff_pcm: None,
                    oracle_pin_rel_err: None,
                    pcie_xfer_mib: None,
                    pcie_bw_gbps: None,
                },
            )
            .is_err()
        );
    }
}
