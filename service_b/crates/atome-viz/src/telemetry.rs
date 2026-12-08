//! Synchronized 1D scalar telemetry (`timeseries.csv`) export.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::VizError;

/// One global core telemetry sample per steady, burnup, or transient step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TelemetryRow {
    pub t_s: f64,
    pub k_eff: f64,
    pub rho_pcm: f64,
    pub power_rel: f64,
    pub t_fuel_max_k: f64,
    pub t_clad_max_k: f64,
    pub t_na_max_k: f64,
    pub min_boil_margin_k: f64,
    pub z_cr_cm: f64,
}

/// Streaming CSV writer for synchronized scalar reactor telemetry.
pub struct TelemetryWriter {
    writer: BufWriter<File>,
}

impl TelemetryWriter {
    /// Create `path` and write the canonical Atome telemetry CSV header.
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

    /// Append one telemetry sample row after verifying finiteness.
    pub fn write_row(&mut self, row: &TelemetryRow) -> Result<(), VizError> {
        let vals = [
            row.t_s,
            row.k_eff,
            row.rho_pcm,
            row.power_rel,
            row.t_fuel_max_k,
            row.t_clad_max_k,
            row.t_na_max_k,
            row.min_boil_margin_k,
            row.z_cr_cm,
        ];
        if vals.iter().any(|&v| !v.is_finite()) {
            return Err(VizError::InvalidData(
                "TelemetryRow contains non-finite value".to_owned(),
            ));
        }
        writeln!(
            self.writer,
            "{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
            row.t_s,
            row.k_eff,
            row.rho_pcm,
            row.power_rel,
            row.t_fuel_max_k,
            row.t_clad_max_k,
            row.t_na_max_k,
            row.min_boil_margin_k,
            row.z_cr_cm
        )?;
        Ok(())
    }

    /// Flush buffered output to disk.
    pub fn flush(&mut self) -> Result<(), VizError> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Summary CSV row emitted by steady-state eigenvalue/kinetics runs (`kinetics.csv`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticsCsvRow {
    pub k_fwd: f64,
    pub k_adj: f64,
    pub delta_k_pcm: f64,
    pub beta_eff_pcm: f64,
    pub lambda_gen_s: f64,
    pub total_power_w: f64,
}

/// Write a single validated `kinetics.csv` summary file.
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
                t_fuel_max_k: 2150.0,
                t_clad_max_k: 890.0,
                t_na_max_k: 820.0,
                min_boil_margin_k: 340.0,
                z_cr_cm: 100.0,
            })
            .expect("row 0");
        writer
            .write_row(&TelemetryRow {
                t_s: 0.1,
                k_eff: 1.001,
                rho_pcm: 100.0,
                power_rel: 1.25,
                t_fuel_max_k: 2190.0,
                t_clad_max_k: 900.0,
                t_na_max_k: 825.0,
                min_boil_margin_k: 335.0,
                z_cr_cm: 105.0,
            })
            .expect("row 1");
        writer.flush().expect("flush");

        let contents = fs::read_to_string(&csv_path).expect("read csv");
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("t_s,k_eff,rho_pcm,power_rel"));

        assert!(
            writer
                .write_row(&TelemetryRow {
                    t_s: f64::NAN,
                    k_eff: 1.0,
                    rho_pcm: 0.0,
                    power_rel: 1.0,
                    t_fuel_max_k: 2150.0,
                    t_clad_max_k: 890.0,
                    t_na_max_k: 820.0,
                    min_boil_margin_k: 340.0,
                    z_cr_cm: 100.0,
                })
                .is_err()
        );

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

        fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }
}
