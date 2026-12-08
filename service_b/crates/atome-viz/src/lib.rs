//! Hybrid visualization and telemetry export for Atome:
//! - `vtk`: pure-Rust `.vtu` + `.pvd` series writer for 3D ParaView cutaways and MP4 animations.
//! - `charts`: pure-Rust vector SVG line/multi-line charts and HiDPI `plotters` PNG outputs.
//! - `heatmap`: pure-Rust vector SVG 2D heatmaps for RZ `(r, z)` and hexagonal `(x, y)` cores.
//! - `telemetry`: synchronized 1D scalar `timeseries.csv` and `kinetics.csv` outputs.

use std::fmt;
use std::fs;
use std::path::Path;

pub const CRATE_NAME: &str = "atome-viz";

pub mod charts;
pub mod heatmap;
pub mod telemetry;
pub mod vtk;

pub(crate) const SVG_FONT_STACK: &str =
    "Atkinson Hyperlegible Next, Helvetica Neue, Arial, sans-serif";

/// Errors returned by visualization and file export backends.
#[derive(Debug)]
pub enum VizError {
    Io(std::io::Error),
    InvalidData(String),
    Render(String),
}

impl fmt::Display for VizError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidData(msg) => write!(f, "invalid visualization data: {msg}"),
            Self::Render(msg) => write!(f, "render error: {msg}"),
        }
    }
}

impl std::error::Error for VizError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidData(_) | Self::Render(_) => None,
        }
    }
}

impl From<std::io::Error> for VizError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

pub(crate) fn ensure_parent_dir(path: &Path) -> Result<(), VizError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub(crate) fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 && c != '\n' && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

fn nice_num(range: f64, round: bool) -> f64 {
    if range <= 0.0 || !range.is_finite() {
        return 1.0;
    }
    let exp = range.log10().floor();
    let pow10 = 10.0_f64.powf(exp);
    let f = range / pow10;
    let nf = if round {
        if f < 1.5 {
            1.0
        } else if f < 3.0 {
            2.0
        } else if f < 7.0 {
            5.0
        } else {
            10.0
        }
    } else if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    nf * pow10
}

pub(crate) fn nice_ticks(lo: f64, hi: f64, max_ticks: usize) -> (Vec<f64>, f64) {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo || max_ticks < 2 {
        return (vec![lo], 1.0);
    }
    let step = nice_num((hi - lo) / ((max_ticks - 1) as f64), true);
    let k_start = (lo / step - 1.0e-11).ceil() as i64;
    let k_end = (hi / step + 1.0e-11).floor() as i64;
    let mut ticks = Vec::new();
    for k in k_start..=k_end {
        let mut t = (k as f64) * step;
        if t.abs() < 1.0e-12 * step {
            t = 0.0;
        }
        if t >= lo - 1.0e-9 * (hi - lo) && t <= hi + 1.0e-9 * (hi - lo) {
            ticks.push(t.clamp(lo, hi));
        }
    }
    if ticks.is_empty() {
        ticks.push(lo);
        ticks.push(hi);
    }
    (ticks, step)
}

pub(crate) fn format_tick_label(val: f64, step: f64) -> String {
    let v = if val.abs() < 1.0e-12 * step.abs().max(1.0e-30) {
        0.0
    } else {
        val
    };
    if v == 0.0 {
        return "0".to_string();
    }
    let mag = v.abs();
    if !(1.0e-3..1.0e4).contains(&mag) {
        let exp = mag.log10().floor() as i32;
        let mant = v / 10.0_f64.powi(exp);
        let mant_str = format!("{mant:.2}");
        let trimmed = mant_str
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
        return format!("{trimmed}e{exp}");
    }
    let dec = if step >= 1.0 - 1.0e-9 {
        0
    } else {
        ((-step.log10().floor()).max(0.0) as usize).min(4)
    };
    let s = format!("{v:.dec$}");
    if dec > 0 && s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

#[cfg(test)]
pub(crate) fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "atome_viz_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}
