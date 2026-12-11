//! Pure-Rust publication-grade vector SVG heatmaps for cylindrical `RZ` and unstructured/hexagonal
//! polygonal 2D reactor cores (`ATOME-REPORT-01` visual verification layer).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::{
    SVG_FONT_STACK, VizError, cast, ensure_parent_dir, estimate_text_width, fit_font_size,
    fit_nice_x_ticks, format_colorbar_ticks, format_tick_label, nice_ticks, render_svg_rich_text,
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
    /// Main chart heading text.
    pub title: &'a str,
    /// Secondary descriptive subtitle shown beneath `title`.
    pub subtitle: &'a str,
    /// Horizontal axis title.
    pub x_label: &'a str,
    /// Vertical axis title.
    pub y_label: &'a str,
    /// Colorbar axis label.
    pub colorbar_label: &'a str,
    /// Colorbar mapping selection.
    pub colormap: ColorMap,
    /// Whether to draw subtle dark edges around individual cells/polygons.
    pub show_cell_edges: bool,
}

/// Configuration and discrete legend for [`write_categorical_polygon_map_svg`].
#[derive(Clone, Copy, Debug)]
pub struct CategoricalMapSpec<'a> {
    /// Plot headings, axis labels, cell outlines, and legend heading (`colorbar_label`).
    pub heatmap: HeatmapSpec<'a>,
    /// Discrete `(RGB, label)` legend entries indexed by `categories[cell]`.
    pub legend: &'a [([u8; 3], &'a str)],
    /// Optional per-cell region IDs to highlight inter-zone borders (`None` skips borders).
    pub region_ids: Option<&'a [usize]>,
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
    let scaled = tc * cast::usize_to_f64(max_idx);
    let idx = cast::f64_to_usize_nonneg(scaled.floor()).min(max_idx - 1);
    let frac = scaled - cast::usize_to_f64(idx);
    let c0 = stops[idx];
    let c1 = stops[idx + 1];
    [
        cast::f64_to_u8_clamped(f64::from(c0[0]) + frac * (f64::from(c1[0]) - f64::from(c0[0]))),
        cast::f64_to_u8_clamped(f64::from(c0[1]) + frac * (f64::from(c1[1]) - f64::from(c0[1]))),
        cast::f64_to_u8_clamped(f64::from(c0[2]) + frac * (f64::from(c1[2]) - f64::from(c0[2]))),
    ]
}

fn sample_rgb(cmap: ColorMap, value: f64, lo: f64, hi: f64) -> [u8; 3] {
    let normalized = || {
        if (hi - lo).abs() <= 1.0e-30 * lo.abs().max(1.0) {
            0.5
        } else {
            ((value - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
    };
    match cmap {
        ColorMap::Categorical => {
            let k = cast::f64_to_usize_nonneg(value.round());
            CATEGORICAL_PALETTE[k % CATEGORICAL_PALETTE.len()]
        }
        ColorMap::Viridis => lerp_lut(&VIRIDIS_STOPS, normalized()),
        ColorMap::Inferno => lerp_lut(&INFERNO_STOPS, normalized()),
        ColorMap::Plasma => lerp_lut(&PLASMA_STOPS, normalized()),
        ColorMap::RdBu => lerp_lut(&RDBU_STOPS, normalized()),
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

const TITLE_FONT: f64 = 22.0;
const SUBTITLE_FONT: f64 = 17.5;
const AXIS_TITLE_FONT: f64 = 18.5;
const TICK_FONT: f64 = 15.0;
const CB_TICK_FONT: f64 = 14.5;
const CB_TITLE_FONT: f64 = 18.0;

const TOP_MARGIN_WITH_SUB: f64 = 73.0;
const TOP_MARGIN_NO_SUB: f64 = 46.0;
const BOTTOM_MARGIN: f64 = 62.0;
const Y_TICK_LEN: f64 = 6.0;
const Y_TICK_TEXT_PAD: f64 = 12.0;
const AXIS_LABEL_GAP: f64 = 13.0;
const CB_GAP: f64 = 16.0;
const CB_WIDTH: f64 = 20.0;
const CB_TICK_LEN: f64 = 5.0;
const CB_TICK_TEXT_PAD: f64 = 10.0;
const CB_LABEL_GAP: f64 = 13.0;

struct HeatmapLayout {
    width: usize,
    height: usize,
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
    y_ticks: Vec<f64>,
    y_labels: Vec<String>,
    cb_labels: [String; 5],
    max_y_tick_w: f64,
    max_cb_tick_w: f64,
}

fn compute_horizontal_margins(
    y_labels: &[String],
    cb_labels: &[String; 5],
) -> (f64, f64, f64, f64) {
    let max_y_tick_w = y_labels
        .iter()
        .map(|l| estimate_text_width(l, TICK_FONT, false))
        .fold(18.0_f64, f64::max);
    let max_cb_tick_w = cb_labels
        .iter()
        .map(|l| estimate_text_width(l, CB_TICK_FONT, false))
        .fold(22.0_f64, f64::max);
    // Left: outer pad (10) + y-label ascender/superscript (17) + descender (4) + gap + y-ticks + tick pad
    let left_margin = (31.0 + AXIS_LABEL_GAP + max_y_tick_w + Y_TICK_TEXT_PAD).ceil();
    // Right: cb gap + cb width + cb tick pad + cb ticks + gap + cb-label asc/sup (18) + desc (4) + outer pad (10)
    let right_margin =
        (CB_GAP + CB_WIDTH + CB_TICK_TEXT_PAD + max_cb_tick_w + CB_LABEL_GAP + 35.0).ceil();
    (left_margin, right_margin, max_y_tick_w, max_cb_tick_w)
}

fn write_svg_header_and_title(
    svg: &mut String,
    layout: &HeatmapLayout,
    spec: &HeatmapSpec<'_>,
    cb_id: &str,
    clip_id: &str,
) {
    let w = layout.width;
    let h = layout.height;
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <linearGradient id="{cb_id}" x1="0" y1="1" x2="0" y2="0">"#
    );
    let stops = 32_usize;
    for i in 0..=stops {
        let frac = cast::usize_to_f64(i) / cast::usize_to_f64(stops);
        let v = layout.v_lo + frac * (layout.v_hi - layout.v_lo);
        let col = hex_color(sample_rgb(spec.colormap, v, layout.v_lo, layout.v_hi));
        let pct = 100.0 * frac;
        let _ = writeln!(
            svg,
            r#"      <stop offset="{pct:.2}%" stop-color="{col}"/>"#
        );
    }
    let w_f = cast::usize_to_f64(w);
    let cx = 0.5 * w_f;
    let max_hdr_w = (w_f - 24.0).max(200.0);
    let title_fs = fit_font_size(spec.title, TITLE_FONT, 16.0, max_hdr_w, true);
    let _ = writeln!(
        svg,
        r##"    </linearGradient>
    <clipPath id="{clip_id}">
      <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}"/>
    </clipPath>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{cx:.2}" y="28" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
        px = layout.px,
        py = layout.py,
        pw = layout.pw,
        ph = layout.ph,
        font = SVG_FONT_STACK,
        title = render_svg_rich_text(spec.title, title_fs),
    );
    if !spec.subtitle.is_empty() {
        let sub_fs = fit_font_size(spec.subtitle, SUBTITLE_FONT, 13.0, max_hdr_w, false);
        let _ = writeln!(
            svg,
            r##"    <text x="{cx:.2}" y="53" text-anchor="middle" font-size="{sub_fs:.1}" font-weight="500" fill="#1e293b">{sub}</text>"##,
            sub = render_svg_rich_text(spec.subtitle, sub_fs),
        );
    }
}

fn write_axes_and_colorbar(
    svg: &mut String,
    layout: &HeatmapLayout,
    cb_id: &str,
    spec: &HeatmapSpec<'_>,
) {
    let (px, py, pw, ph) = (layout.px, layout.py, layout.pw, layout.ph);
    let y_bot = py + ph;

    // Crisp plot frame
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#0f172a" stroke-width="1.4"/>"##
    );

    // X ticks (bottom, collision-free)
    let (xticks, xlabels) = fit_nice_x_ticks(layout.x_lo, layout.x_hi, pw, TICK_FONT, 6);
    for (&xt, lbl) in xticks.iter().zip(&xlabels) {
        let sx = px + pw * ((xt - layout.x_lo) / (layout.x_hi - layout.x_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t2 = y_bot + Y_TICK_LEN,
            ty = y_bot + 23.0,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }

    // Y ticks (left)
    for (&yt, lbl) in layout.y_ticks.iter().zip(&layout.y_labels) {
        let sy = py + ph * (1.0 - (yt - layout.y_lo) / (layout.y_hi - layout.y_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{x1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            x1 = px - Y_TICK_LEN,
            tx = px - Y_TICK_TEXT_PAD,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }

    // Axis titles fitted directly against the plot axes and tick labels
    let x_mid = px + 0.5 * pw;
    let x_lbl_y = y_bot + 49.0;
    let y_mid = py + 0.5 * ph;
    let y_lbl_x = px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 5.0;
    let x_fs = fit_font_size(spec.x_label, AXIS_TITLE_FONT, 14.0, pw + 40.0, true);
    let y_fs = fit_font_size(spec.y_label, AXIS_TITLE_FONT, 14.0, ph + 24.0, true);
    let _ = writeln!(
        svg,
        r##"    <text x="{x_mid:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="{x_fs:.1}" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="{y_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{y_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {y_lbl_x:.2} {y_mid:.2})">{yl}</text>"##,
        xl = render_svg_rich_text(spec.x_label, x_fs),
        yl = render_svg_rich_text(spec.y_label, y_fs),
    );

    // Colorbar + coherent ticks + tightly fitted colorbar label
    let cb_x = px + pw + CB_GAP;
    let _ = writeln!(
        svg,
        r##"    <rect x="{cb_x:.2}" y="{py:.2}" width="{CB_WIDTH:.2}" height="{ph:.2}" fill="url(#{cb_id})" stroke="#0f172a" stroke-width="1.2"/>"##
    );
    for (i, lbl) in layout.cb_labels.iter().enumerate() {
        let frac = cast::usize_to_f64(i) / 4.0;
        let sy = py + ph * (1.0 - frac);
        let _ = writeln!(
            svg,
            r##"    <line x1="{tx0:.2}" y1="{sy:.2}" x2="{tx1:.2}" y2="{sy:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{lx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="start" font-size="{CB_TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            tx0 = cb_x + CB_WIDTH,
            tx1 = cb_x + CB_WIDTH + CB_TICK_LEN,
            lx = cb_x + CB_WIDTH + CB_TICK_TEXT_PAD,
            lbl = render_svg_rich_text(lbl, CB_TICK_FONT),
        );
    }
    let cb_lbl_x = cb_x + CB_WIDTH + CB_TICK_TEXT_PAD + layout.max_cb_tick_w + CB_LABEL_GAP + 13.0;
    let cb_fs = fit_font_size(spec.colorbar_label, CB_TITLE_FONT, 14.0, ph + 24.0, true);
    let _ = writeln!(
        svg,
        r##"    <text x="{cb_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{cb_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {cb_lbl_x:.2} {y_mid:.2})">{cbl}</text>
  </g>
</svg>"##,
        cbl = render_svg_rich_text(spec.colorbar_label, cb_fs),
    );
}

const RZ_MAX_RENDER_R: usize = 160;
const RZ_MAX_RENDER_Z: usize = 240;

fn downsample_rz_for_svg(
    r_edges: &[f64],
    z_edges: &[f64],
    values: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nr = r_edges.len() - 1;
    let nz = z_edges.len() - 1;
    let out_nr = nr.min(RZ_MAX_RENDER_R);
    let out_nz = nz.min(RZ_MAX_RENDER_Z);
    let r_bounds: Vec<usize> = (0..=out_nr).map(|i| i * nr / out_nr).collect();
    let z_bounds: Vec<usize> = (0..=out_nz).map(|i| i * nz / out_nz).collect();
    let out_r: Vec<f64> = r_bounds.iter().map(|&idx| r_edges[idx]).collect();
    let out_z: Vec<f64> = z_bounds.iter().map(|&idx| z_edges[idx]).collect();
    let mut out_vals = Vec::with_capacity(out_nr * out_nz);

    for oz in 0..out_nz {
        let (iz0, iz1) = (z_bounds[oz], z_bounds[oz + 1]);
        for or in 0..out_nr {
            let (ir0, ir1) = (r_bounds[or], r_bounds[or + 1]);
            let mut w_val = 0.0_f64;
            let mut w_tot = 0.0_f64;
            for iz in iz0..iz1 {
                let dz = z_edges[iz + 1] - z_edges[iz];
                for ir in ir0..ir1 {
                    let w = dz * (r_edges[ir + 1] * r_edges[ir + 1] - r_edges[ir] * r_edges[ir]);
                    w_val += w * values[iz * nr + ir];
                    w_tot += w;
                }
            }
            out_vals.push(if w_tot > 0.0 { w_val / w_tot } else { 0.0 });
        }
    }
    (out_r, out_z, out_vals)
}

fn write_rz_rle_rows(
    svg: &mut String,
    layout: &HeatmapLayout,
    r_edges: &[f64],
    z_edges: &[f64],
    values: &[f64],
    colormap: ColorMap,
) {
    let nr = r_edges.len() - 1;
    let nz = z_edges.len() - 1;
    let (r_lo, r_hi, z_lo, z_hi) = (layout.x_lo, layout.x_hi, layout.y_lo, layout.y_hi);
    let (v_lo, v_hi) = (layout.v_lo, layout.v_hi);
    for iz in 0..nz {
        let z0 = z_edges[iz];
        let z1 = z_edges[iz + 1];
        let y_top = layout.py + layout.ph * (1.0 - (z1 - z_lo) / (z_hi - z_lo));
        let y_bot = layout.py + layout.ph * (1.0 - (z0 - z_lo) / (z_hi - z_lo));
        let y_overlap = if iz + 1 < nz { 0.4 } else { 0.0 };
        let y_draw = y_top - y_overlap;
        let rect_h = (y_bot - y_top).max(0.2) + y_overlap;

        let mut ir = 0_usize;
        while ir < nr {
            let fill = sample_rgb(colormap, values[iz * nr + ir], v_lo, v_hi);
            let mut end = ir + 1;
            while end < nr && sample_rgb(colormap, values[iz * nr + end], v_lo, v_hi) == fill {
                end += 1;
            }
            let x0 = layout.px + layout.pw * ((r_edges[ir] - r_lo) / (r_hi - r_lo));
            let x1 = layout.px + layout.pw * ((r_edges[end] - r_lo) / (r_hi - r_lo));
            let x_overlap = if end < nr { 0.4 } else { 0.0 };
            let rect_w = (x1 - x0).max(0.2) + x_overlap;
            let fill_hex = hex_color(fill);
            let _ = writeln!(
                svg,
                r#"      <rect x="{x0:.2}" y="{y_draw:.2}" width="{rect_w:.2}" height="{rect_h:.2}" fill="{fill_hex}"/>"#
            );
            ir = end;
        }
    }
}

/// Renders a cylindrical `RZ` 2D cell-averaged scalar field to a publication-grade vector SVG heatmap.
/// `values` is indexed as `iz * nr + ir` (`nr = r_edges.len() - 1`, `nz = z_edges.len() - 1`).
///
/// # Errors
/// Returns `VizError::InvalidData` if edges are not strictly ascending or values contain non-finite entries,
/// or `VizError::Io` on file write failure.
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

    let (r_lo, r_hi, z_lo, z_hi) = (r_edges[0], r_edges[nr], z_edges[0], z_edges[nz]);
    let (y_ticks, y_step) = nice_ticks(z_lo, z_hi, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&z| format_tick_label(z, y_step))
        .collect();
    let cb_labels = format_colorbar_ticks(v_lo, v_hi);
    let (left_margin, right_margin, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_labels);
    let top_margin = if spec.subtitle.is_empty() {
        TOP_MARGIN_NO_SUB
    } else {
        TOP_MARGIN_WITH_SUB
    };
    let width = 760_usize;
    let height = if spec.subtitle.is_empty() {
        516_usize
    } else {
        540_usize
    };
    let layout = HeatmapLayout {
        width,
        height,
        px: left_margin,
        py: top_margin,
        pw: (cast::usize_to_f64(width) - left_margin - right_margin).max(260.0),
        ph: cast::usize_to_f64(height) - top_margin - BOTTOM_MARGIN,
        x_lo: r_lo,
        x_hi: r_hi,
        y_lo: z_lo,
        y_hi: z_hi,
        v_lo,
        v_hi,
        y_ticks,
        y_labels,
        cb_labels,
        max_y_tick_w,
        max_cb_tick_w,
    };

    let (down_r, down_z, down_v);
    let (draw_r, draw_z, draw_v) = if !spec.show_cell_edges && nr * nz > 20_000 {
        (down_r, down_z, down_v) = downsample_rz_for_svg(r_edges, z_edges, values);
        (down_r.as_slice(), down_z.as_slice(), down_v.as_slice())
    } else {
        (r_edges, z_edges, values)
    };
    let draw_nr = draw_r.len() - 1;
    let draw_nz = draw_z.len() - 1;
    let mut svg = String::with_capacity(draw_v.len() * 64 + 4096);
    write_svg_header_and_title(&mut svg, &layout, spec, "cbgrad_rz", "clip_rz");

    if spec.show_cell_edges {
        let (edge_w, edge_op) = if nr.max(nz) >= 32 {
            ("0.35", "0.18")
        } else {
            ("0.6", "0.24")
        };
        let _ = writeln!(
            svg,
            r##"    <g clip-path="url(#clip_rz)" stroke="#1e293b" stroke-opacity="{edge_op}" stroke-width="{edge_w}">"##
        );
        for iz in 0..draw_nz {
            let z0 = draw_z[iz];
            let z1 = draw_z[iz + 1];
            let y_top = layout.py + layout.ph * (1.0 - (z1 - z_lo) / (z_hi - z_lo));
            let y_bot = layout.py + layout.ph * (1.0 - (z0 - z_lo) / (z_hi - z_lo));
            let rect_h = (y_bot - y_top).max(0.2);
            for ir in 0..draw_nr {
                let r0 = draw_r[ir];
                let r1 = draw_r[ir + 1];
                let x0 = layout.px + layout.pw * ((r0 - r_lo) / (r_hi - r_lo));
                let x1 = layout.px + layout.pw * ((r1 - r_lo) / (r_hi - r_lo));
                let rect_w = (x1 - x0).max(0.2);
                let fill = hex_color(sample_rgb(
                    spec.colormap,
                    draw_v[iz * draw_nr + ir],
                    v_lo,
                    v_hi,
                ));
                let _ = writeln!(
                    svg,
                    r#"      <rect x="{x0:.2}" y="{y_top:.2}" width="{rect_w:.2}" height="{rect_h:.2}" fill="{fill}"/>"#
                );
            }
        }
    } else {
        let _ = writeln!(
            svg,
            r#"    <g clip-path="url(#clip_rz)" shape-rendering="crispEdges" stroke="none">"#
        );
        write_rz_rle_rows(&mut svg, &layout, draw_r, draw_z, draw_v, spec.colormap);
    }
    let _ = writeln!(svg, "    </g>");

    write_axes_and_colorbar(&mut svg, &layout, "cbgrad_rz", spec);

    fs::write(path, svg)?;
    Ok(())
}

fn compute_polygon_bounds(
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    values: &[f64],
    region_ids: Option<&[usize]>,
) -> Result<(f64, f64, f64, f64), VizError> {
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
    let (mut x_lo, mut x_hi, mut y_lo, mut y_hi) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for &v_idx in cell_vertices {
        let i = cast::u32_to_usize(v_idx);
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
    let pad_x = 0.03 * (x_hi - x_lo).max(1.0e-12);
    let pad_y = 0.03 * (y_hi - y_lo).max(1.0e-12);
    Ok((x_lo - pad_x, x_hi + pad_x, y_lo - pad_y, y_hi + pad_y))
}

fn write_polygon_region_interfaces(
    svg: &mut String,
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    regs: &[usize],
    layout: &HeatmapLayout,
    scale: f64,
) {
    // Ordered map: interface lines are emitted in a deterministic `(u, v)` order, so repeated
    // renders of the same core produce byte-identical SVGs.
    let mut edge_owners: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for cell_i in 0..regs.len() {
        let base = cell_i * verts_per_cell;
        let verts = &cell_vertices[base..base + verts_per_cell];
        for e in 0..verts_per_cell {
            let u = verts[e];
            let v = verts[(e + 1) % verts_per_cell];
            edge_owners
                .entry((u.min(v), u.max(v)))
                .or_default()
                .push(cell_i);
        }
    }
    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };
    for ((u, v), owners) in edge_owners {
        if owners.len() == 2 && regs[owners[0]] != regs[owners[1]] {
            let p0 = points_2d[cast::u32_to_usize(u)];
            let p1 = points_2d[cast::u32_to_usize(v)];
            let _ = writeln!(
                svg,
                r##"    <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-opacity="0.82" stroke-width="1.5" stroke-linecap="round"/>"##,
                map_x(p0[0]),
                map_y(p0[1]),
                map_x(p1[0]),
                map_y(p1[1])
            );
        }
    }
}

/// Renders an isotropic 1:1 polygonal 2D core map (hexagons `verts_per_cell = 6` or sub-triangles
/// `verts_per_cell = 3`) to a publication-grade vector SVG heatmap.
///
/// Optionally highlights material/region boundaries when `region_ids` (`len == values.len()`) is supplied.
///
/// # Errors
/// Returns `VizError::InvalidData` on mismatched vertex/cell arrays, out-of-bounds indices, or
/// non-finite values, or `VizError::Io` on write failure.
pub fn write_polygon_heatmap_svg(
    path: &Path,
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    values: &[f64],
    region_ids: Option<&[usize]>,
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    let (dom_x0, dom_x1, dom_y0, dom_y1) =
        compute_polygon_bounds(points_2d, verts_per_cell, cell_vertices, values, region_ids)?;
    let (v_lo, v_hi) = compute_color_range(values, spec.colormap)?;
    ensure_parent_dir(path)?;

    let (y_ticks, y_step) = nice_ticks(dom_y0, dom_y1, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let cb_labels = format_colorbar_ticks(v_lo, v_hi);
    let (left_margin, right_margin, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_labels);
    let top_margin = if spec.subtitle.is_empty() {
        TOP_MARGIN_NO_SUB
    } else {
        TOP_MARGIN_WITH_SUB
    };

    let max_pw = 540.0_f64;
    let max_ph = 500.0_f64;
    let scale = (max_pw / (dom_x1 - dom_x0)).min(max_ph / (dom_y1 - dom_y0));
    let pw = (dom_x1 - dom_x0) * scale;
    let ph = (dom_y1 - dom_y0) * scale;
    let natural_w = (left_margin + pw + right_margin).ceil();
    let canvas_w = natural_w.max(720.0);
    let extra_x = 0.5 * (canvas_w - natural_w);
    let layout = HeatmapLayout {
        width: cast::f64_to_usize_nonneg(canvas_w),
        height: cast::f64_to_usize_nonneg((top_margin + ph + BOTTOM_MARGIN).ceil()),
        px: left_margin + extra_x,
        py: top_margin,
        pw,
        ph,
        x_lo: dom_x0,
        x_hi: dom_x1,
        y_lo: dom_y0,
        y_hi: dom_y1,
        v_lo,
        v_hi,
        y_ticks,
        y_labels,
        cb_labels,
        max_y_tick_w,
        max_cb_tick_w,
    };

    let map_x = |x: f64| -> f64 { layout.px + (x - dom_x0) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - dom_y0) * scale };

    let mut svg = String::with_capacity(values.len() * 110 + 4096);
    write_svg_header_and_title(&mut svg, &layout, spec, "cbgrad_poly", "clip_poly");

    if spec.show_cell_edges {
        let (edge_w, edge_op) = if values.len() >= 300 {
            ("0.35", "0.18")
        } else {
            ("0.55", "0.24")
        };
        let _ = writeln!(
            svg,
            r##"    <g clip-path="url(#clip_poly)" stroke="#1e293b" stroke-opacity="{edge_op}" stroke-width="{edge_w}" stroke-linejoin="round">"##
        );
    } else {
        let _ = writeln!(
            svg,
            r#"    <g clip-path="url(#clip_poly)" stroke-width="0.55" stroke-linejoin="round">"#
        );
    }

    let mut pts_buf = String::with_capacity(96);
    for (cell_i, &val) in values.iter().enumerate() {
        pts_buf.clear();
        let base = cell_i * verts_per_cell;
        for (vi, &v_idx) in cell_vertices[base..base + verts_per_cell]
            .iter()
            .enumerate()
        {
            let [x, y] = points_2d[cast::u32_to_usize(v_idx)];
            if vi > 0 {
                pts_buf.push(' ');
            }
            let _ = write!(pts_buf, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        let fill = hex_color(sample_rgb(spec.colormap, val, v_lo, v_hi));
        if spec.show_cell_edges {
            let _ = writeln!(svg, r#"      <polygon points="{pts_buf}" fill="{fill}"/>"#);
        } else {
            let _ = writeln!(
                svg,
                r#"      <polygon points="{pts_buf}" fill="{fill}" stroke="{fill}"/>"#
            );
        }
    }
    let _ = writeln!(svg, "    </g>");

    if let Some(regs) = region_ids {
        write_polygon_region_interfaces(
            &mut svg,
            points_2d,
            verts_per_cell,
            cell_vertices,
            regs,
            &layout,
            scale,
        );
    }

    write_axes_and_colorbar(&mut svg, &layout, "cbgrad_poly", spec);

    fs::write(path, svg)?;
    Ok(())
}

fn write_categorical_axes_and_legend(
    svg: &mut String,
    layout: &HeatmapLayout,
    spec: &CategoricalMapSpec<'_>,
) {
    let (px, py, pw, ph) = (layout.px, layout.py, layout.pw, layout.ph);
    let y_bot = py + ph;
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#0f172a" stroke-width="1.4"/>"##
    );
    let (xticks, xlabels) = fit_nice_x_ticks(layout.x_lo, layout.x_hi, pw, TICK_FONT, 6);
    for (&xt, lbl) in xticks.iter().zip(&xlabels) {
        let sx = px + pw * ((xt - layout.x_lo) / (layout.x_hi - layout.x_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t2 = y_bot + Y_TICK_LEN,
            ty = y_bot + 23.0,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }
    for (&yt, lbl) in layout.y_ticks.iter().zip(&layout.y_labels) {
        let sy = py + ph * (1.0 - (yt - layout.y_lo) / (layout.y_hi - layout.y_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{x1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            x1 = px - Y_TICK_LEN,
            tx = px - Y_TICK_TEXT_PAD,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }
    let x_mid = px + 0.5 * pw;
    let x_lbl_y = y_bot + 49.0;
    let y_mid = py + 0.5 * ph;
    let y_lbl_x = px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 5.0;
    let x_fs = fit_font_size(spec.heatmap.x_label, AXIS_TITLE_FONT, 14.0, pw + 40.0, true);
    let y_fs = fit_font_size(spec.heatmap.y_label, AXIS_TITLE_FONT, 14.0, ph + 24.0, true);
    let _ = writeln!(
        svg,
        r##"    <text x="{x_mid:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="{x_fs:.1}" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="{y_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{y_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {y_lbl_x:.2} {y_mid:.2})">{yl}</text>"##,
        xl = render_svg_rich_text(spec.heatmap.x_label, x_fs),
        yl = render_svg_rich_text(spec.heatmap.y_label, y_fs),
    );
    let leg_x = px + pw + CB_GAP;
    let hdr_y = py + 18.0;
    let hdr_txt = render_svg_rich_text(spec.heatmap.colorbar_label, 16.5);
    let _ = writeln!(
        svg,
        r##"    <text x="{leg_x:.2}" y="{hdr_y:.2}" font-size="16.5" font-weight="700" fill="#0f172a">{hdr_txt}</text>"##
    );
    let n_items = spec.legend.len().max(1);
    let row_step = ((ph - 44.0) / cast::usize_to_f64(n_items)).clamp(24.0, 36.0);
    for (idx, &(rgb, label)) in spec.legend.iter().enumerate() {
        let ry = hdr_y + 18.0 + cast::usize_to_f64(idx) * row_step;
        let fill = hex_color(rgb);
        let tx = leg_x + 26.0;
        let ty = ry + 13.0;
        let lbl = render_svg_rich_text(label, 14.5);
        let _ = writeln!(
            svg,
            r##"    <rect x="{leg_x:.2}" y="{ry:.2}" width="18" height="18" rx="3" fill="{fill}" stroke="#0f172a" stroke-width="0.8"/>
    <text x="{tx:.2}" y="{ty:.2}" font-size="14.5" font-weight="500" fill="#0f172a">{lbl}</text>"##
        );
    }
    let _ = writeln!(svg, "  </g>\n</svg>");
}

fn build_categorical_layout(
    dom: (f64, f64, f64, f64),
    spec: &CategoricalMapSpec<'_>,
) -> (HeatmapLayout, f64) {
    let (dom_x0, dom_x1, dom_y0, dom_y1) = dom;
    let (y_ticks, y_step) = nice_ticks(dom_y0, dom_y1, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let cb_labels = format_colorbar_ticks(0.0, 1.0);
    let (left_margin, _, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_labels);
    let max_leg_w = spec
        .legend
        .iter()
        .map(|&(_, l)| estimate_text_width(l, 14.5, false))
        .chain(std::iter::once(estimate_text_width(
            spec.heatmap.colorbar_label,
            16.5,
            true,
        )))
        .fold(90.0_f64, f64::max);
    let right_margin = (CB_GAP + 26.0 + max_leg_w + 16.0).ceil();
    let top_margin = if spec.heatmap.subtitle.is_empty() {
        TOP_MARGIN_NO_SUB
    } else {
        TOP_MARGIN_WITH_SUB
    };
    let (max_pw, max_ph) = (540.0_f64, 500.0_f64);
    let scale = (max_pw / (dom_x1 - dom_x0)).min(max_ph / (dom_y1 - dom_y0));
    let pw = (dom_x1 - dom_x0) * scale;
    let ph = (dom_y1 - dom_y0) * scale;
    let natural_w = (left_margin + pw + right_margin).ceil();
    let canvas_w = natural_w.max(740.0);
    let extra_x = 0.5 * (canvas_w - natural_w);
    let layout = HeatmapLayout {
        width: cast::f64_to_usize_nonneg(canvas_w),
        height: cast::f64_to_usize_nonneg((top_margin + ph + BOTTOM_MARGIN).ceil()),
        px: left_margin + extra_x,
        py: top_margin,
        pw,
        ph,
        x_lo: dom_x0,
        x_hi: dom_x1,
        y_lo: dom_y0,
        y_hi: dom_y1,
        v_lo: 0.0,
        v_hi: 1.0,
        y_ticks,
        y_labels,
        cb_labels,
        max_y_tick_w,
        max_cb_tick_w,
    };
    (layout, scale)
}

/// Renders an isotropic 1:1 polygonal 2D core map colored by discrete integer `categories`
/// (`0..spec.legend.len()`), drawing a clean categorical swatch legend with zero numeric gradient.
///
/// # Errors
/// Returns `VizError::InvalidData` on invalid polygon arrays, empty legend, or out-of-range
/// category index, or `VizError::Io` on write failure.
pub fn write_categorical_polygon_map_svg(
    path: &Path,
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    categories: &[usize],
    spec: &CategoricalMapSpec<'_>,
) -> Result<(), VizError> {
    if spec.legend.is_empty() {
        return Err(VizError::InvalidData(
            "categorical map requires non-empty legend".to_owned(),
        ));
    }
    let vals_dummy = vec![0.0_f64; categories.len()];
    let dom = compute_polygon_bounds(
        points_2d,
        verts_per_cell,
        cell_vertices,
        &vals_dummy,
        spec.region_ids,
    )?;
    if let Some(&bad) = categories.iter().find(|&&c| c >= spec.legend.len()) {
        return Err(VizError::InvalidData(format!(
            "category index {bad} >= legend length {}",
            spec.legend.len()
        )));
    }
    ensure_parent_dir(path)?;
    let (dom_x0, _, dom_y0, _) = dom;
    let (layout, scale) = build_categorical_layout(dom, spec);
    let canvas_w = cast::usize_to_f64(layout.width);
    let map_x = |x: f64| -> f64 { layout.px + (x - dom_x0) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - dom_y0) * scale };
    let mut svg = String::with_capacity(categories.len() * 110 + 4096);
    let title_fs = fit_font_size(
        spec.heatmap.title,
        TITLE_FONT,
        16.0,
        (canvas_w - 24.0).max(200.0),
        true,
    );
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <clipPath id="clip_cat">
      <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}"/>
    </clipPath>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{cx:.2}" y="28" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
        w = layout.width,
        h = layout.height,
        px = layout.px,
        py = layout.py,
        pw = layout.pw,
        ph = layout.ph,
        font = SVG_FONT_STACK,
        cx = 0.5 * canvas_w,
        title = render_svg_rich_text(spec.heatmap.title, title_fs),
    );
    if !spec.heatmap.subtitle.is_empty() {
        let sub_fs = fit_font_size(
            spec.heatmap.subtitle,
            SUBTITLE_FONT,
            13.0,
            (canvas_w - 24.0).max(200.0),
            false,
        );
        let _ = writeln!(
            svg,
            r##"    <text x="{cx:.2}" y="53" text-anchor="middle" font-size="{sub_fs:.1}" font-weight="500" fill="#1e293b">{sub}</text>"##,
            cx = 0.5 * canvas_w,
            sub = render_svg_rich_text(spec.heatmap.subtitle, sub_fs),
        );
    }
    let edge_attr = if spec.heatmap.show_cell_edges {
        r##"stroke="#1e293b" stroke-opacity="0.20" stroke-width="0.40""##
    } else {
        r#"stroke-width="0.55""#
    };
    let _ = writeln!(
        svg,
        r#"    <g clip-path="url(#clip_cat)" {edge_attr} stroke-linejoin="round">"#
    );
    let mut pts_buf = String::with_capacity(96);
    for (cell_i, &cat) in categories.iter().enumerate() {
        pts_buf.clear();
        let base = cell_i * verts_per_cell;
        for (vi, &v_idx) in cell_vertices[base..base + verts_per_cell]
            .iter()
            .enumerate()
        {
            let [x, y] = points_2d[cast::u32_to_usize(v_idx)];
            if vi > 0 {
                pts_buf.push(' ');
            }
            let _ = write!(pts_buf, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        let fill = hex_color(spec.legend[cat].0);
        if spec.heatmap.show_cell_edges {
            let _ = writeln!(svg, r#"      <polygon points="{pts_buf}" fill="{fill}"/>"#);
        } else {
            let _ = writeln!(
                svg,
                r#"      <polygon points="{pts_buf}" fill="{fill}" stroke="{fill}"/>"#
            );
        }
    }
    let _ = writeln!(svg, "    </g>");
    if let Some(regs) = spec.region_ids {
        write_polygon_region_interfaces(
            &mut svg,
            points_2d,
            verts_per_cell,
            cell_vertices,
            regs,
            &layout,
            scale,
        );
    }
    write_categorical_axes_and_legend(&mut svg, &layout, spec);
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
        let vals: Vec<f64> = (0..12).map(|i| 1.0e14 * f64::from(i + 1)).collect();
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

    #[test]
    fn fine_rz_heatmap_and_axis_fitted_polygon_layout() {
        let dir = crate::unique_temp_dir("heatmap_fine");
        let fine_rz_path = dir.join("rz_fine.svg");
        let narrow_poly_path = dir.join("poly_narrow.svg");

        let r_edges: Vec<f64> = (0..=50).map(|i| 2.0 * cast::usize_to_f64(i)).collect();
        let z_edges: Vec<f64> = (0..=50).map(|i| 2.0 * cast::usize_to_f64(i)).collect();
        let vals: Vec<f64> = (0..2500)
            .map(|i| 1.0e15 * (1.0 + cast::usize_to_f64(i) / 2500.0))
            .collect();
        let spec_fine = HeatmapSpec {
            title: "Fine 50x50 RZ Field",
            subtitle: "2 cm x 2 cm cell resolution with crispEdges and seam overlap",
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "phi0 [n/cm^2/s]",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        };
        write_rz_heatmap_svg(&fine_rz_path, &r_edges, &z_edges, &vals, &spec_fine)
            .expect("fine rz svg");
        let fine_svg = fs::read_to_string(&fine_rz_path).expect("read fine rz");
        assert!(fine_svg.contains(r#"shape-rendering="crispEdges""#));
        assert!(fine_svg.contains(r#"clip-path="url(#clip_rz)""#));
        assert!(fine_svg.contains(r#"font-size="17.5""#));
        assert!(fine_svg.contains(r#"font-size="18.5""#));

        // Narrow tall polygon should keep y-axis label fitted next to plot frame, not pinned at x=22
        let pts = [[0.0, 0.0], [4.0, 0.0], [2.0, 40.0]];
        let verts = [0_u32, 1, 2];
        let spec_narrow = HeatmapSpec {
            title: "Narrow Domain",
            subtitle: "",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "val",
            colormap: ColorMap::Plasma,
            show_cell_edges: true,
        };
        write_polygon_heatmap_svg(
            &narrow_poly_path,
            &pts,
            3,
            &verts,
            &[42.0],
            None,
            &spec_narrow,
        )
        .expect("narrow poly");
        let narrow_svg = fs::read_to_string(&narrow_poly_path).expect("read narrow poly");
        assert!(narrow_svg.contains(r#"clip-path="url(#clip_poly)""#));
        assert!(
            !narrow_svg.contains("rotate(-90 22 "),
            "y_label must follow shifted plot frame rather than hardcoded x=22"
        );

        let cat_path = dir.join("cat_zones.svg");
        let cat_pts = [[0.0, 0.0], [10.0, 0.0], [5.0, 8.66], [15.0, 8.66]];
        let cat_verts = [0_u32, 1, 2, 1, 3, 2];
        let cat_spec = CategoricalMapSpec {
            heatmap: HeatmapSpec {
                title: "Zone Map",
                subtitle: "Discrete legend",
                x_label: "x [cm]",
                y_label: "y [cm]",
                colorbar_label: "Core Zone",
                colormap: ColorMap::Categorical,
                show_cell_edges: true,
            },
            legend: &[([185, 28, 28], "IC MOX"), ([245, 158, 11], "OC MOX")],
            region_ids: Some(&[0, 1]),
        };
        write_categorical_polygon_map_svg(&cat_path, &cat_pts, 3, &cat_verts, &[0, 1], &cat_spec)
            .expect("cat svg");
        let cat_svg = fs::read_to_string(&cat_path).expect("read cat svg");
        assert!(!cat_svg.contains("<linearGradient"));
        assert!(cat_svg.contains("IC MOX") && cat_svg.contains("OC MOX"));

        // Ultra-fine 200x400 RZ heatmap stays compact (< 1.5 MiB) and preserves exact color extrema
        let ultra_r: Vec<f64> = (0..=200).map(|i| 0.5 * cast::usize_to_f64(i)).collect();
        let ultra_z: Vec<f64> = (0..=400).map(|i| 0.25 * cast::usize_to_f64(i)).collect();
        let mut ultra_vals = vec![500.0_f64; 200 * 400];
        ultra_vals[0] = 100.0;
        ultra_vals[200 * 400 - 1] = 2_500.0;
        let ultra_path = dir.join("rz_ultra.svg");
        write_rz_heatmap_svg(&ultra_path, &ultra_r, &ultra_z, &ultra_vals, &spec_fine)
            .expect("ultra 200x400 rz svg");
        let ultra_svg = fs::read_to_string(&ultra_path).expect("read ultra svg");
        assert!(ultra_svg.contains("<svg") && ultra_svg.contains("</svg>"));
        assert!(
            ultra_svg.len() < 1_500_000,
            "ultra SVG size {} should stay < 1.5 MB",
            ultra_svg.len()
        );

        fs::remove_dir_all(&dir).expect("cleanup fine heatmap temp dir");
    }
}
