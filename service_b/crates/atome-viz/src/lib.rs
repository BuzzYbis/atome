//! Hybrid visualization and telemetry export for Atome:
//! - `vtk`: pure-Rust `.vtu` + `.pvd` series writer for 3D ParaView cutaways and MP4 animations.
//! - `charts`: `plotters` 2D charts and maps to SVG / PNG (and GIF/MP4 frame sequences).
//! - `telemetry`: synchronized 1D scalar `timeseries.csv` output.

use std::fmt;

pub const CRATE_NAME: &str = "atome-viz";

pub mod charts;
pub mod telemetry;
pub mod vtk;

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
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}
