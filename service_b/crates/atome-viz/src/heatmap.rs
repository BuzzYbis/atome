//! Pure-Rust publication-grade vector SVG heatmaps for cylindrical `RZ` and unstructured/hexagonal
//! polygonal 2D reactor cores (`ATOME-REPORT-01` visual verification layer).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::{
    SVG_FONT_STACK, VizError, ensure_parent_dir, escape_xml, format_tick_label, nice_ticks,
};

/// Perceptually-uniform scientific and categorical colormaps for reactor field plots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMap {
    /// Sequential blue–teal–green–yellow (`phi_0`, scalar quantities).
    Viridis,
    /// Sequential black–crimson–amber–bright cream (power density, temperature).
    Inferno,
    /// Sequential indigo–magenta–orange–yellow (adjoint flux / importance).
    Plasma,
    /// Diverging blue–white–red centered at `0.0` when data spans zero (`phi_2`, reactivity).
    RdBu,
    /// Distinct high-contrast Okabe–Ito categorical palette for material/zone maps.
    Categorical,
}

/// Configuration for SVG heatmap titles, axis labels, colorbar, and cell outlines.
#[derive(Clone, Copy, Debug)]
pub struct HeatmapSpec<'a> {
    pub title: &'a str,
    pub subtitle: &'a str,
    pub x_label: &'a str,
    pub y_label: &'a str,
    pub colorbar_label: &'a str,
    pub colormap: ColorMap,
    pub show_cell_edges: bool,
}

const VIRIDIS_STOPS: [[u8; 3]; 16] = [
    [68, 1, 84],
    [72, 27, 109],
    [70, 50, 126],
    [62, 74, 137],
    [54, 92, 141],
    [46, 110, 142],
    [39, 127, 142],
    [33, 144, 141],
    [31, 161, 135],
    [46, 179, 124],
    [74, 193, 109],
    [115, 208, 86],
    [160, 218, 57],
    [208, 225, 28],
    [244, 230, 30],
    [253, 231, 37],
];

const INFERNO_STOPS: [[u8; 3]; 16] = [
    [0, 0, 4],
    [17, 10, 48],
    [48, 12, 92],
    [84, 15, 109],
    [120, 28, 109],
    [154, 40, 101],
    [187, 55, 84],
    [214, 75, 64],
    [237, 105, 37],
    [249, 140, 10],
    [252, 175, 19],
    [247, 209, 61],
    [242, 235, 110],
    [246, 247, 166],
    [250, 253, 209],
    [252, 255, 164],
];

const PLASMA_STOPS: [[u8; 3]; 16] = [
    [13, 8, 135],
    [53, 4, 152],
    [84, 2, 163],
    [116, 1, 168],
    [144, 13, 164],
    [171, 36, 148],
    [194, 60, 129],
    [213, 84, 110],
    [229, 107, 93],
    [242, 132, 75],
    [251, 159, 58],
    [253, 189, 43],
    [249, 220, 36],
    [240, 249, 33],
    [244, 251, 70],
    [248, 252, 120],
];

const RDBU_STOPS: [[u8; 3]; 11] = [
    [5, 48, 97],
    [33, 102, 172],
    [67, 147, 195],
    [146, 197, 222],
    [209, 229, 240],
    [247, 247, 247],
    [253, 219, 199],
    [244, 165, 130],
    [214, 96, 77],
    [178, 24, 43],
    [103, 0, 31],
];

const CATEGORICAL_PALETTE: [[u8; 3]; 8] = [
    [30, 136, 229], // core fuel blue
    [230, 159, 0],  // blanket amber
    [0, 158, 115],  // sodium teal
    [204, 121, 167],
    [213, 94, 0],
    [86, 180, 233],
    [240, 228, 66],
    [100, 116, 139],
];

fn lerp_lut(stops: &[[u8; 3]], t: f64) -> [u8; 3] {
    let tc = t.clamp(0.0, 1.0);
    let max_idx = stops.len() - 1;
    let scaled = tc * (max_idx as f64);
    let idx = (scaled.floor() as usize).min(max_idx - 1);
    let frac = scaled - (idx as f64);
    let c0 = stops[idx];
    let c1 = stops[idx + 1];
    [
        (c0[0] as f64 + frac * (c1[0] as f64 - c0[0] as f64)).round() as u8,
        (c0[1] as f64 + frac * (c1[1] as f64 - c0[1] as f64)).round() as u8,
        (c0[2] as f64 + frac * (c1[2] as f64 - c0[2] as f64)).round() as u8,
    ]
}

fn sample_rgb(cmap: ColorMap, value: f64, lo: f64, hi: f64) -> [u8; 3] {
    if cmap == ColorMap::Categorical {
        let k = if value.is_finite() && value >= 0.0 {
            value.round() as usize
        } else {
            0
        };
        return CATEGORICAL_PALETTE[k % CATEGORICAL_PALETTE.len()];
    }
    let t = if (hi - lo).abs() <= 1.0e-30 * lo.abs().max(1.0) {
        0.5
    } else {
        ((value - lo) / (hi - lo)).clamp(0.0, 1.0)
    };
    match cmap {
        ColorMap::Viridis => lerp_lut(&VIRIDIS_STOPS, t),
        ColorMap::Inferno => lerp_lut(&INFERNO_STOPS, t),
        ColorMap::Plasma => lerp_lut(&PLASMA_STOPS, t),
        ColorMap::RdBu => lerp_lut(&RDBU_STOPS, t),
        ColorMap::Categorical => unreachable!(),
    }
}

fn hex_color(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn compute_color_range(values: &[f64], cmap: ColorMap) -> Result<(f64, f64), VizError> {
    if values.is_empty() {
        return Err(VizError::InvalidData(
            "heatmap values must not be empty".to_owned(),
        ));
    }
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(VizError::InvalidData(format!(
                "non-finite heatmap cell value: {v}"
            )));
        }
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    if cmap == ColorMap::RdBu && vmin < 0.0 && vmax > 0.0 {
        let abs_max = vmin.abs().max(vmax.abs());
        Ok((-abs_max, abs_max))
    } else if (vmax - vmin).abs() <= 1.0e-14 * vmin.abs().max(1.0) {
        let pad = vmin.abs().max(1.0) * 0.05;
        Ok((vmin - pad, vmax + pad))
    } else {
        Ok((vmin, vmax))
    }
}

fn check_strictly_ascending(edges: &[f64], label: &str) -> Result<(), VizError> {
    if edges.len() < 2 {
        return Err(VizError::InvalidData(format!(
            "heatmap `{label}` requires at least 2 edges"
        )));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(VizError::InvalidData(format!(
            "heatmap `{label}` contains non-finite coordinate"
        )));
    }
    for w in edges.windows(2) {
        if w[1] <= w[0] {
            return Err(VizError::InvalidData(format!(
                "heatmap `{label}` must be strictly ascending"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_svg_header_and_title(
    svg: &mut String,
    width: usize,
    height: usize,
    spec: &HeatmapSpec<'_>,
    cb_id: &str,
    v_lo: f64,
    v_hi: f64,
) {
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <linearGradient id="{cb_id}" x1="0" y1="1" x2="0" y2="0">"#
    );
    let stops = 32_usize;
    for i in 0..=stops {
        let frac = (i as f64) / (stops as f64);
        let v = v_lo + frac * (v_hi - v_lo);
        let col = hex_color(sample_rgb(spec.colormap, v, v_lo, v_hi));
        let pct = 100.0 * frac;
        let _ = writeln!(
            svg,
            r#"      <stop offset="{pct:.2}%" stop-color="{col}"/>"#
        );
    }
    let _ = writeln!(
        svg,
        r##"    </linearGradient>
  </defs>
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{cx}" y="30" text-anchor="middle" font-size="18" font-weight="700">{title}</text>"##,
        font = SVG_FONT_STACK,
        cx = width / 2,
        title = escape_xml(spec.title),
    );
    if !spec.subtitle.is_empty() {
        let _ = writeln!(
            svg,
            r##"    <text x="{cx}" y="50" text-anchor="middle" font-size="12" fill="#475569">{sub}</text>"##,
            cx = width / 2,
            sub = escape_xml(spec.subtitle),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn write_axes_and_colorbar(
    svg: &mut String,
    px: f64,
    py: f64,
    pw: f64,
    ph: f64,
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    v_lo: f64,
    v_hi: f64,
    cb_id: &str,
    spec: &HeatmapSpec<'_>,
) {
    // Plot frame
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#1e293b" stroke-width="1.2"/>"##
    );

    // X ticks (bottom)
    let (xticks, xstep) = nice_ticks(x_lo, x_hi, 6);
    for &xt in &xticks {
        let sx = px + pw * ((xt - x_lo) / (x_hi - x_lo));
        let y_bot = py + ph;
        let lbl = format_tick_label(xt, xstep);
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#1e293b" stroke-width="1"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="11" fill="#334155">{lbl}</text>"##,
            t2 = y_bot + 5.0,
            ty = y_bot + 20.0,
            lbl = escape_xml(&lbl),
        );
    }

    // Y ticks (left)
    let (yticks, ystep) = nice_ticks(y_lo, y_hi, 6);
    for &yt in &yticks {
        let sy = py + ph * (1.0 - (yt - y_lo) / (y_hi - y_lo));
        let lbl = format_tick_label(yt, ystep);
        let _ = writeln!(
            svg,
            r##"    <line x1="{x1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#1e293b" stroke-width="1"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="11" fill="#334155">{lbl}</text>"##,
            x1 = px - 5.0,
            tx = px - 9.0,
            lbl = escape_xml(&lbl),
        );
    }

    // Axis titles
    let x_mid = px + 0.5 * pw;
    let y_lbl_pos = py + ph + 42.0;
    let y_mid = py + 0.5 * ph;
    let _ = writeln!(
        svg,
        r##"    <text x="{x_mid:.2}" y="{y_lbl_pos:.2}" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="22" y="{y_mid:.2}" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a" transform="rotate(-90 22 {y_mid:.2})">{yl}</text>"##,
        xl = escape_xml(spec.x_label),
        yl = escape_xml(spec.y_label),
    );

    // Colorbar
    let cb_x = px + pw + 24.0;
    let cb_w = 18.0;
    let _ = writeln!(
        svg,
        r##"    <rect x="{cb_x:.2}" y="{py:.2}" width="{cb_w:.2}" height="{ph:.2}" fill="url(#{cb_id})" stroke="#1e293b" stroke-width="1"/>"##
    );
    let cb_tick_step = (v_hi - v_lo) / 4.0;
    for i in 0..=4 {
        let frac = (i as f64) / 4.0;
        let val = v_lo + frac * (v_hi - v_lo);
        let sy = py + ph * (1.0 - frac);
        let lbl = format_tick_label(val, cb_tick_step.max(1.0e-30));
        let _ = writeln!(
            svg,
            r##"    <line x1="{tx0:.2}" y1="{sy:.2}" x2="{tx1:.2}" y2="{sy:.2}" stroke="#1e293b" stroke-width="1"/>
    <text x="{lx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="start" font-size="10.5" fill="#334155">{lbl}</text>"##,
            tx0 = cb_x + cb_w,
            tx1 = cb_x + cb_w + 4.0,
            lx = cb_x + cb_w + 8.0,
            lbl = escape_xml(&lbl),
        );
    }
    let cb_lbl_x = cb_x + cb_w + 68.0;
    let _ = writeln!(
        svg,
        r##"    <text x="{cb_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a" transform="rotate(-90 {cb_lbl_x:.2} {y_mid:.2})">{cbl}</text>
  </g>
</svg>"##,
        cbl = escape_xml(spec.colorbar_label),
    );
}

/// Renders a cylindrical `RZ` 2D cell-averaged scalar field to a publication-grade vector SVG heatmap.
/// `values` is indexed as `iz * nr + ir` (`nr = r_edges.len() - 1`, `nz = z_edges.len() - 1`).
pub fn write_rz_heatmap_svg(
    path: &Path,
    r_edges: &[f64],
    z_edges: &[f64],
    values: &[f64],
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    check_strictly_ascending(r_edges, "r_edges")?;
    check_strictly_ascending(z_edges, "z_edges")?;
    let nr = r_edges.len() - 1;
    let nz = z_edges.len() - 1;
    if values.len() != nr * nz {
        return Err(VizError::InvalidData(format!(
            "RZ heatmap values length ({}) != nr * nz ({})",
            values.len(),
            nr * nz
        )));
    }
    let (v_lo, v_hi) = compute_color_range(values, spec.colormap)?;
    ensure_parent_dir(path)?;

    let width = 860_usize;
    let height = 560_usize;
    let px = 82.0_f64;
    let py = 70.0_f64;
    let pw = 610.0_f64;
    let ph = 420.0_f64;
    let r_lo = r_edges[0];
    let r_hi = r_edges[nr];
    let z_lo = z_edges[0];
    let z_hi = z_edges[nz];

    let mut svg = String::with_capacity(values.len() * 110 + 4096);
    write_svg_header_and_title(&mut svg, width, height, spec, "cbgrad_rz", v_lo, v_hi);

    for iz in 0..nz {
        let z0 = z_edges[iz];
        let z1 = z_edges[iz + 1];
        let y_top = py + ph * (1.0 - (z1 - z_lo) / (z_hi - z_lo));
        let y_bot = py + ph * (1.0 - (z0 - z_lo) / (z_hi - z_lo));
        let rect_h = (y_bot - y_top).max(0.2);

        for ir in 0..nr {
            let r0 = r_edges[ir];
            let r1 = r_edges[ir + 1];
            let x0 = px + pw * ((r0 - r_lo) / (r_hi - r_lo));
            let x1 = px + pw * ((r1 - r_lo) / (r_hi - r_lo));
            let rect_w = (x1 - x0).max(0.2);
            let fill = hex_color(sample_rgb(spec.colormap, values[iz * nr + ir], v_lo, v_hi));

            if spec.show_cell_edges {
                let _ = writeln!(
                    svg,
                    r##"    <rect x="{x0:.2}" y="{y_top:.2}" width="{rect_w:.2}" height="{rect_h:.2}" fill="{fill}" stroke="#1e293b" stroke-opacity="0.22" stroke-width="0.6"/>"##
                );
            } else {
                let _ = writeln!(
                    svg,
                    r#"    <rect x="{x0:.2}" y="{y_top:.2}" width="{rect_w:.2}" height="{rect_h:.2}" fill="{fill}" stroke="{fill}" stroke-width="0.4"/>"#
                );
            }
        }
    }

    write_axes_and_colorbar(
        &mut svg,
        px,
        py,
        pw,
        ph,
        r_lo,
        r_hi,
        z_lo,
        z_hi,
        v_lo,
        v_hi,
        "cbgrad_rz",
        spec,
    );

    fs::write(path, svg)?;
    Ok(())
}

/// Renders an isotropic 1:1 polygonal 2D core map (hexagons `verts_per_cell = 6` or sub-triangles
/// `verts_per_cell = 3`) to a publication-grade vector SVG heatmap.
///
/// Optionally highlights material/region boundaries when `region_ids` (`len == values.len()`) is supplied.
pub fn write_polygon_heatmap_svg(
    path: &Path,
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    values: &[f64],
    region_ids: Option<&[usize]>,
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    if points_2d.is_empty() || verts_per_cell < 3 {
        return Err(VizError::InvalidData(
            "polygon heatmap requires non-empty points_2d and verts_per_cell >= 3".to_owned(),
        ));
    }
    let n_cells = values.len();
    if cell_vertices.len() != n_cells * verts_per_cell {
        return Err(VizError::InvalidData(format!(
            "cell_vertices length ({}) != n_cells * verts_per_cell ({})",
            cell_vertices.len(),
            n_cells * verts_per_cell
        )));
    }
    if let Some(regs) = region_ids
        && regs.len() != n_cells
    {
        return Err(VizError::InvalidData(format!(
            "region_ids length ({}) != values length ({n_cells})",
            regs.len()
        )));
    }
    for &p in points_2d {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(VizError::InvalidData(
                "polygon heatmap points_2d contains non-finite coordinate".to_owned(),
            ));
        }
    }
    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for &v_idx in cell_vertices {
        let i = v_idx as usize;
        if i >= points_2d.len() {
            return Err(VizError::InvalidData(format!(
                "polygon vertex index {i} >= points_2d len {}",
                points_2d.len()
            )));
        }
        let [x, y] = points_2d[i];
        x_lo = x_lo.min(x);
        x_hi = x_hi.max(x);
        y_lo = y_lo.min(y);
        y_hi = y_hi.max(y);
    }
    let dx = (x_hi - x_lo).max(1.0e-12);
    let dy = (y_hi - y_lo).max(1.0e-12);
    let pad_x = 0.04 * dx;
    let pad_y = 0.04 * dy;
    let dom_x0 = x_lo - pad_x;
    let dom_x1 = x_hi + pad_x;
    let dom_y0 = y_lo - pad_y;
    let dom_y1 = y_hi + pad_y;

    let (v_lo, v_hi) = compute_color_range(values, spec.colormap)?;
    ensure_parent_dir(path)?;

    let width = 860_usize;
    let height = 640_usize;
    let max_pw = 590.0_f64;
    let max_ph = 496.0_f64;
    let scale = (max_pw / (dom_x1 - dom_x0)).min(max_ph / (dom_y1 - dom_y0));
    let pw = (dom_x1 - dom_x0) * scale;
    let ph = (dom_y1 - dom_y0) * scale;
    let px = 86.0 + 0.5 * (max_pw - pw);
    let py = 72.0 + 0.5 * (max_ph - ph);

    let map_x = |x: f64| -> f64 { px + (x - dom_x0) * scale };
    let map_y = |y: f64| -> f64 { py + ph - (y - dom_y0) * scale };

    let mut svg = String::with_capacity(n_cells * 140 + 4096);
    write_svg_header_and_title(&mut svg, width, height, spec, "cbgrad_poly", v_lo, v_hi);

    let mut pts_buf = String::with_capacity(96);
    for (cell_i, &val) in values.iter().enumerate() {
        pts_buf.clear();
        let base = cell_i * verts_per_cell;
        for (vi, &v_idx) in cell_vertices[base..base + verts_per_cell]
            .iter()
            .enumerate()
        {
            let [x, y] = points_2d[v_idx as usize];
            if vi > 0 {
                pts_buf.push(' ');
            }
            let _ = write!(pts_buf, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        let fill = hex_color(sample_rgb(spec.colormap, val, v_lo, v_hi));
        if spec.show_cell_edges {
            let _ = writeln!(
                svg,
                r##"    <polygon points="{pts_buf}" fill="{fill}" stroke="#1e293b" stroke-opacity="0.22" stroke-width="0.5"/>"##
            );
        } else {
            let _ = writeln!(
                svg,
                r#"    <polygon points="{pts_buf}" fill="{fill}" stroke="{fill}" stroke-width="0.45"/>"#
            );
        }
    }

    // Highlight inter-region boundaries cleanly when `region_ids` is provided
    if let Some(regs) = region_ids {
        let mut edge_owners: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (cell_i, _) in values.iter().enumerate() {
            let base = cell_i * verts_per_cell;
            let verts = &cell_vertices[base..base + verts_per_cell];
            for e in 0..verts_per_cell {
                let u = verts[e];
                let v = verts[(e + 1) % verts_per_cell];
                let key = (u.min(v), u.max(v));
                edge_owners.entry(key).or_default().push(cell_i);
            }
        }
        for ((u, v), owners) in edge_owners {
            let is_interface = owners.len() == 2 && regs[owners[0]] != regs[owners[1]];
            if is_interface {
                let p0 = points_2d[u as usize];
                let p1 = points_2d[v as usize];
                let _ = writeln!(
                    svg,
                    r##"    <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-opacity="0.7" stroke-width="1.15" stroke-linecap="round"/>"##,
                    map_x(p0[0]),
                    map_y(p0[1]),
                    map_x(p1[0]),
                    map_y(p1[1])
                );
            }
        }
    }

    write_axes_and_colorbar(
        &mut svg,
        px,
        py,
        pw,
        ph,
        dom_x0,
        dom_x1,
        dom_y0,
        dom_y1,
        v_lo,
        v_hi,
        "cbgrad_poly",
        spec,
    );

    fs::write(path, svg)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rz_and_polygon_heatmaps_and_validation() {
        let dir = crate::unique_temp_dir("heatmap");
        let rz_path = dir.join("rz_flux.svg");
        let hex_path = dir.join("hex_phi2.svg");

        let r_edges = [0.0, 20.0, 40.0, 60.0];
        let z_edges = [0.0, 25.0, 50.0, 75.0, 100.0];
        let vals: Vec<f64> = (0..12).map(|i| 1.0e14 * ((i + 1) as f64)).collect();
        let spec_rz = HeatmapSpec {
            title: "RZ Scalar Flux",
            subtitle: "Mid-cycle 2-zone MOX",
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "phi0 [n/cm2/s]",
            colormap: ColorMap::Inferno,
            show_cell_edges: true,
        };
        write_rz_heatmap_svg(&rz_path, &r_edges, &z_edges, &vals, &spec_rz).expect("rz svg");
        let rz_svg = fs::read_to_string(&rz_path).expect("read rz svg");
        assert!(rz_svg.contains("<svg") && rz_svg.contains("</svg>"));
        assert!(rz_svg.contains("<linearGradient id=\"cbgrad_rz\""));
        assert!(rz_svg.contains("<rect"));

        // Two adjacent triangles with signed values to exercise RdBu centering + region interface
        let pts = [[0.0, 0.0], [10.0, 0.0], [5.0, 8.66], [15.0, 8.66]];
        let verts = [0_u32, 1, 2, 1, 3, 2];
        let poly_vals = [-0.25, 0.75];
        let regs = [0_usize, 1_usize];
        let spec_poly = HeatmapSpec {
            title: "Hexagonal Phi2",
            subtitle: "Diverging moment & interface",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "phi2 [-]",
            colormap: ColorMap::RdBu,
            show_cell_edges: false,
        };
        write_polygon_heatmap_svg(
            &hex_path,
            &pts,
            3,
            &verts,
            &poly_vals,
            Some(&regs),
            &spec_poly,
        )
        .expect("poly svg");
        let hex_svg = fs::read_to_string(&hex_path).expect("read poly svg");
        assert!(hex_svg.contains("<polygon"));
        // Interface line between regions 0 and 1
        assert!(hex_svg.contains("stroke=\"#0f172a\""));

        // Exercise remaining colormaps cleanly
        let _ = sample_rgb(ColorMap::Viridis, 0.5, 0.0, 1.0);
        let _ = sample_rgb(ColorMap::Plasma, 0.5, 0.0, 1.0);
        let _ = sample_rgb(ColorMap::Categorical, 2.0, 0.0, 5.0);

        // Negative validation must fail before creating files
        let bad_path = dir.join("must_not_exist.svg");
        assert!(
            write_rz_heatmap_svg(&bad_path, &r_edges, &z_edges, &[f64::NAN; 12], &spec_rz).is_err()
        );
        assert!(
            write_polygon_heatmap_svg(&bad_path, &pts, 3, &verts, &[1.0], None, &spec_poly)
                .is_err()
        );
        assert!(!bad_path.exists());

        fs::remove_dir_all(&dir).expect("cleanup heatmap temp dir");
    }
}
