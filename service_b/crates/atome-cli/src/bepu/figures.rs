// SPDX-License-Identifier: MIT

//! Figures of the `M8c` ensemble stages: the S-curve, the steady-state `CDFs`, and the transient
//! envelopes. Each figure is drawn by one function, used both by the live run and by
//! `atome-cli bepu-replot <dir>`, which redraws a results folder from its `CSVs` (for example the
//! GPU-run folders under `docs/results_gpu/<slot>/m8c_bench`) without solving anything again.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    BandSpec, EcdfSpec, LineSeriesSpec, VLineSpec, write_band_chart_svg,
    write_ecdf_chart_svg, write_multi_line_chart_svg,
};

// - constants section                                                                - //
/// Dark tone of series blue for the ensemble mean drawn over its (blue) envelope.
const MEAN_COLOR: &str = "#1e3a8a";
/// Ink of the nominal-value reference line.
const NOMINAL_COLOR: &str = "#0f172a";
/// Replicas needed for a first-order one-sided Wilks 95/95 bound.
const WILKS_95_95_MIN: usize = 59;

// - functions section                                                                - //
/// The quantity of an axis label without its unit: "Peak fuel temperature [K]" gives
/// "Peak fuel temperature". Titles carry the quantity, axes carry quantity and unit.
fn quantity(label: &str) -> &str {
    label.split(" [").next().unwrap_or(label)
}

/// The bank S-curve: inserted worth against insertion fraction.
pub(crate) fn write_scurve_svg(
    path: &Path,
    points: &[(f64, f64)],
    cells: usize,
) -> Result<(), String> {
    write_multi_line_chart_svg(
        path,
        &format!(
            "SCP S-curve: {} insertions in one batch ({cells} cells × 33 groups)",
            points.len()
        ),
        "SCP insertion (fraction of the fissile height)",
        "Inserted worth [pcm]",
        &[LineSeriesSpec {
            label: "inserted worth",
            color: SERIES_COLORS[0],
            points,
        }],
    )
    .map_err(|e| format!("S-curve svg: {e:?}"))
}

// - structures section                                                               - //
/// One steady-state output: its replica values, the nominal run and the Wilks bounds.
pub(crate) struct SteadyCdf<'a> {
    pub(crate) label: &'a str,
    pub(crate) values: &'a [f64],
    pub(crate) nominal: Option<f64>,
    pub(crate) bounds: Option<(f64, f64)>,
}

// - functions section                                                                - //
/// Empirical CDF of a steady-state output across the replicas, with the nominal value and the
/// one-sided 95/95 bounds marked.
pub(crate) fn write_steady_cdf_svg(
    path: &Path,
    cdf: &SteadyCdf<'_>,
) -> Result<(), String> {
    let finite: Vec<f64> = cdf
        .values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let mut refs: Vec<VLineSpec<'_>> = Vec::new();
    if let Some(x) = cdf.nominal.filter(|x| x.is_finite()) {
        refs.push(VLineSpec {
            label: "nominal",
            color: NOMINAL_COLOR,
            x,
            dashed: true,
        });
    }
    if let Some((lo, hi)) = cdf
        .bounds
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
    {
        refs.push(VLineSpec {
            label: "95/95 bounds",
            color: SERIES_COLORS[1],
            x: lo,
            dashed: false,
        });
        refs.push(VLineSpec {
            label: "",
            color: SERIES_COLORS[1],
            x: hi,
            dashed: false,
        });
    }
    write_ecdf_chart_svg(
        path,
        &format!(
            "Steady state, {} replicas: {}",
            finite.len(),
            quantity(cdf.label)
        ),
        cdf.label,
        &EcdfSpec {
            label: "replicas",
            color: SERIES_COLORS[0],
            values: &finite,
        },
        &refs,
    )
    .map_err(|e| format!("cdf svg: {e:?}"))
}

// - structures section                                                               - //
/// A transient envelope on the time grid.
pub(crate) struct Fan<'a> {
    pub(crate) scenario: &'a str,
    pub(crate) label: &'a str,
    pub(crate) replicas: usize,
    pub(crate) time: &'a [f64],
    pub(crate) mean: &'a [f64],
    pub(crate) lower: &'a [f64],
    pub(crate) upper: &'a [f64],
}

// - functions section                                                                - //
/// Transient envelope: the shaded band between the lower and upper bounds (Wilks 95/95 from 59
/// replicas on, the sample range below) with the ensemble mean on top.
pub(crate) fn write_fan_svg(path: &Path, fan: &Fan<'_>) -> Result<(), String> {
    let band_label = if fan.replicas >= WILKS_95_95_MIN {
        "95/95 envelope"
    } else {
        "sample range"
    };
    let mean_pts: Vec<(f64, f64)> = fan
        .time
        .iter()
        .copied()
        .zip(fan.mean.iter().copied())
        .collect();
    write_band_chart_svg(
        path,
        &format!(
            "{}, {} replicas: {}",
            fan.scenario.to_uppercase(),
            fan.replicas,
            quantity(fan.label)
        ),
        "Time [s]",
        fan.label,
        &BandSpec {
            label: band_label,
            color: SERIES_COLORS[0],
            x: fan.time,
            lower: fan.lower,
            upper: fan.upper,
        },
        &[LineSeriesSpec {
            label: "mean",
            color: MEAN_COLOR,
            points: &mean_pts,
        }],
    )
    .map_err(|e| format!("fan svg: {e:?}"))
}

// - structures section                                                               - //
/// A parsed CSV file: header and rows of fields.
struct Csv {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Csv {
    // constructors
    /// Parses a comma-separated file into trimmed header names and row fields,
    /// skipping blank lines.
    fn read(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines
            .next()
            .ok_or_else(|| format!("{}: empty file", path.display()))?
            .split(',')
            .map(|h| h.trim().to_owned())
            .collect();
        let rows = lines
            .map(|l| l.split(',').map(|f| f.trim().to_owned()).collect())
            .collect();
        Ok(Self { header, rows })
    }

    // functions
    /// Returns the zero-based column index matching `name`, if present.
    fn col(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|h| h == name)
    }

    /// Column `name` as numbers; empty or unparsable fields become NaN.
    fn f64_col(&self, name: &str) -> Option<Vec<f64>> {
        let c = self.col(name)?;
        Some(
            self.rows
                .iter()
                .map(|r| r.get(c).and_then(|f| f.parse().ok()).unwrap_or(f64::NAN))
                .collect(),
        )
    }

    /// Field `name` of the row whose first field equals `key`.
    fn lookup(&self, key: &str, name: &str) -> Option<f64> {
        let c = self.col(name)?;
        self.rows
            .iter()
            .find(|r| r.first().is_some_and(|k| k == key))
            .and_then(|r| r.get(c))
            .and_then(|f| f.parse().ok())
    }
}

// - functions section                                                                - //
/// Redraws `scurve.svg` in `dir` from `scurve.csv` and optional `scurve_summary.csv`.
fn replot_scurve(dir: &Path, written: &mut Vec<PathBuf>) -> Result<(), String> {
    let csv = Csv::read(&dir.join("scurve.csv"))?;
    let (Some(x), Some(y)) =
        (csv.f64_col("insertion"), csv.f64_col("inserted_worth_pcm"))
    else {
        return Err("scurve.csv lacks insertion / inserted_worth_pcm".to_owned());
    };
    let cells = Csv::read(&dir.join("scurve_summary.csv"))
        .ok()
        .and_then(|s| s.f64_col("cells"))
        .and_then(|c| c.first().copied())
        .and_then(|c| atome_kernel::cast::f64_to_usize_trunc(c.round()).ok())
        .unwrap_or(0);
    let points: Vec<(f64, f64)> = x.into_iter().zip(y).collect();
    let path = dir.join("scurve.svg");
    write_scurve_svg(&path, &points, cells)?;
    written.push(path);
    Ok(())
}

// - constants section                                                                - //
/// Steady outputs drawn as CDFs: `(column, axis label)`.
pub(crate) const STEADY_CDFS: [(&str, &str); 2] = [
    ("t_fuel_peak_k", "Peak fuel temperature [K]"),
    ("k_hot", "k_{eff} at hot full power [-]"),
];

// - functions section                                                                - //
/// Redraws empirical CDF SVGs (`cdf_<name>.svg`) for every [`STEADY_CDFS`] column present in
/// `replicas.csv`, overlaying `nominal.csv` and `summary.csv` Wilks bounds when available.
fn replot_steady(dir: &Path, written: &mut Vec<PathBuf>) -> Result<(), String> {
    let replicas = Csv::read(&dir.join("replicas.csv"))?;
    let nominal = Csv::read(&dir.join("nominal.csv")).ok();
    let summary = Csv::read(&dir.join("summary.csv")).ok();
    for (name, label) in STEADY_CDFS {
        let Some(values) = replicas.f64_col(name) else {
            continue;
        };
        let nominal_v = nominal
            .as_ref()
            .and_then(|n| n.f64_col(name))
            .and_then(|v| v.first().copied());
        let bounds = summary.as_ref().and_then(|s| {
            Some((
                s.lookup(name, "lower_95_95")?,
                s.lookup(name, "upper_95_95")?,
            ))
        });
        let path = dir.join(format!("cdf_{name}.svg"));
        write_steady_cdf_svg(
            &path,
            &SteadyCdf {
                label,
                values: &values,
                nominal: nominal_v,
                bounds,
            },
        )?;
        written.push(path);
    }
    Ok(())
}

/// Redraws transient fan-chart SVGs (`fan_<key>.svg`) for `scenario` from `fan_<key>.csv`
/// files present in `dir`.
fn replot_transient(
    dir: &Path,
    scenario: &str,
    written: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let replicas = Csv::read(&dir.join("summary.csv"))
        .ok()
        .and_then(|s| s.f64_col("n_replicas"))
        .and_then(|v| v.first().copied())
        .and_then(|n| atome_kernel::cast::f64_to_usize_trunc(n.round()).ok())
        .unwrap_or(0);
    for (key, label) in crate::bepu::transient::SERIES {
        let csv_path = dir.join(format!("fan_{key}.csv"));
        if !csv_path.is_file() {
            continue;
        }
        let csv = Csv::read(&csv_path)?;
        let cols = ["time_s", "mean", "lower", "upper"].map(|c| csv.f64_col(c));
        let [Some(time), Some(mean), Some(lower), Some(upper)] = cols else {
            return Err(format!("{}: missing a column", csv_path.display()));
        };
        let path = dir.join(format!("fan_{key}.svg"));
        write_fan_svg(
            &path,
            &Fan {
                scenario,
                label,
                replicas,
                time: &time,
                mean: &mean,
                lower: &lower,
                upper: &upper,
            },
        )?;
        written.push(path);
    }
    Ok(())
}

/// Redraws every M8c figure found under `dir` (an `m8c_bench` folder) from its CSVs.
pub(crate) fn replot_bepu_dir(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut written = Vec::new();
    if dir.join("scurve").join("scurve.csv").is_file() {
        replot_scurve(&dir.join("scurve"), &mut written)?;
    }
    if dir.join("steady").join("replicas.csv").is_file() {
        replot_steady(&dir.join("steady"), &mut written)?;
    }
    for scenario in ["crw", "ulof"] {
        let sub = dir.join(format!("transient_{scenario}"));
        if sub.is_dir() {
            replot_transient(&sub, scenario, &mut written)?;
        }
    }
    Ok(written)
}

/// `atome-cli bepu-replot <m8c_bench dir> [...]`: redraw the M8c figures from their CSVs.
pub(crate) fn dispatch_bepu_replot(args: &[String]) -> ExitCode {
    let dirs: Vec<&String> = args.iter().skip(2).collect();
    if dirs.is_empty() {
        eprintln!("usage: atome-cli bepu-replot <m8c_bench dir> [<m8c_bench dir> ...]");
        return ExitCode::from(2);
    }
    for d in dirs {
        match replot_bepu_dir(Path::new(d)) {
            Ok(written) => {
                for p in &written {
                    println!("bepu-replot: wrote {}", p.display());
                }
                if written.is_empty() {
                    eprintln!("bepu-replot: no M8c CSV found under {d}");
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("bepu-replot {d}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
