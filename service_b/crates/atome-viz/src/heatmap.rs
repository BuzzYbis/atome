// SPDX-License-Identifier: MIT

//! Pure-Rust publication-grade vector SVG heatmaps for cylindrical `RZ` and unstructured/hexagonal
//! polygonal 2D reactor cores (`ATOME-REPORT-01` visual verification layer).
//!
//! Includes perceptually uniform sRGB lookup tables, adaptive `RZ` output (per-cell vector rects,
//! run-length-merged rows, or nearest-sampled base64 PNG), fixed- and mixed-arity polygon maps
//! with a 2× supersampled triangle rasterizer, a deterministic collinear sweep for T-junction-free
//! inter-region borders, and discrete categorical swatch maps.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::{
    FONT_AXIS_TITLE, FONT_LEGEND, FONT_MIN, FONT_SUBTITLE, FONT_TICK, FONT_TITLE,
    NO_DATA_RGB, SVG_FONT_STACK, VizError, cast, colorbar_ticks, ensure_parent_dir,
    estimate_text_width, fit_font_size, fit_nice_x_ticks, format_tick_label, nice_ticks,
    render_svg_rich_text,
};

// - enumerations section                                                             - //

/// Perceptually uniform scientific and categorical colormaps for reactor field plots.
///
/// There is deliberately no rainbow map: hue-cycling ramps (jet, turbo) invent boundaries where
/// the data has none and do not survive colour-vision deficiencies or greyscale printing.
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

// - structures section                                                               - //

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

/// 16-stop perceptually uniform `Viridis` sRGB lookup table.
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

/// 16-stop perceptually uniform `Inferno` sRGB lookup table.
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

/// 16-stop perceptually uniform `Plasma` sRGB lookup table.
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

/// 11-stop diverging `RdBu` (blue–white–red) sRGB lookup table centered at index `5`.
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

/// 8-color Okabe–Ito categorical sRGB palette for material/zone maps.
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

/// Piecewise-linear sRGB interpolation across `stops` for normalized `t` clamped to `[0.0, 1.0]`.
fn lerp_lut(stops: &[[u8; 3]], t: f64) -> [u8; 3] {
    let tc = t.clamp(0.0, 1.0);
    let max_idx = stops.len() - 1;
    let scaled = tc * cast::usize_to_f64(max_idx);
    let idx = cast::f64_to_usize_nonneg(scaled.floor()).min(max_idx - 1);
    let frac = scaled - cast::usize_to_f64(idx);
    let c0 = stops[idx];
    let c1 = stops[idx + 1];
    [
        cast::f64_to_u8_clamped(
            f64::from(c0[0]) + frac * (f64::from(c1[0]) - f64::from(c0[0])),
        ),
        cast::f64_to_u8_clamped(
            f64::from(c0[1]) + frac * (f64::from(c1[1]) - f64::from(c0[1])),
        ),
        cast::f64_to_u8_clamped(
            f64::from(c0[2]) + frac * (f64::from(c1[2]) - f64::from(c0[2])),
        ),
    ]
}

/// Maps `value` on `[lo, hi]` to sRGB via `cmap` (`f64::NAN` maps to `NO_DATA_RGB`).
fn sample_rgb(cmap: ColorMap, value: f64, lo: f64, hi: f64) -> [u8; 3] {
    // NaN marks a cell without a value (e.g. a non-fuel assembly in a power map).
    if value.is_nan() {
        return NO_DATA_RGB;
    }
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

/// Formats an `[r, g, b]` triplet as a lowercase `#rrggbb` SVG hex color string.
fn hex_color(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

/// Color range of the finite values; NaN cells (no data) are skipped, infinities rejected.
fn compute_color_range(values: &[f64], cmap: ColorMap) -> Result<(f64, f64), VizError> {
    if values.is_empty() {
        return Err(VizError::InvalidData(
            "heatmap values must not be empty".to_owned(),
        ));
    }
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            continue;
        }
        if !v.is_finite() {
            return Err(VizError::InvalidData(format!(
                "non-finite heatmap cell value: {v}"
            )));
        }
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    if vmin > vmax {
        return Err(VizError::InvalidData(
            "heatmap has no finite cell value".to_owned(),
        ));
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

/// Validates that coordinate `edges` has at least two finite, strictly ascending entries.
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

// Typography comes from the crate root so heatmaps and line charts print at the same sizes.
const TITLE_FONT: f64 = FONT_TITLE;
const SUBTITLE_FONT: f64 = FONT_SUBTITLE;
const AXIS_TITLE_FONT: f64 = FONT_AXIS_TITLE;
const TICK_FONT: f64 = FONT_TICK;
const CB_TICK_FONT: f64 = FONT_TICK - 1.0;
const CB_TITLE_FONT: f64 = FONT_AXIS_TITLE - 1.0;
/// Categorical legend: heading and item label sizes, swatch edge.
const LEG_HEAD_FONT: f64 = FONT_LEGEND;
const LEG_ITEM_FONT: f64 = FONT_LEGEND - 2.0;
const LEG_SWATCH: f64 = 24.0;

const TITLE_BASELINE: f64 = 36.0;
const SUBTITLE_BASELINE: f64 = 66.0;
const TOP_MARGIN_WITH_SUB: f64 = 84.0;
const TOP_MARGIN_NO_SUB: f64 = 58.0;
const BOTTOM_MARGIN: f64 = 80.0;
const X_TICK_LABEL_DY: f64 = 31.0;
const X_TITLE_DY: f64 = 65.0;
const Y_TICK_LEN: f64 = 8.0;
const Y_TICK_TEXT_PAD: f64 = 14.0;
const AXIS_LABEL_GAP: f64 = 14.0;
/// Room left of the y tick labels for the rotated y-axis title.
const Y_TITLE_BAND: f64 = 40.0;
const CB_GAP: f64 = 18.0;
const CB_WIDTH: f64 = 26.0;
const CB_TICK_LEN: f64 = 7.0;
const CB_TICK_TEXT_PAD: f64 = 12.0;
const CB_LABEL_GAP: f64 = 14.0;
/// Room right of the colorbar ticks for the rotated colorbar title.
const CB_TITLE_BAND: f64 = 40.0;

/// Resolved SVG canvas size, plot box (`px`, `py`, `pw`, `ph` in `px`), extents, and ticks.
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
    /// Colorbar ticks as `(fraction along the bar from the bottom, label)`.
    cb_ticks: Vec<(f64, String)>,
    max_y_tick_w: f64,
    max_cb_tick_w: f64,
}

/// Computes `(left_margin, right_margin, max_y_tick_w, max_cb_tick_w)` from estimated tick widths.
fn compute_horizontal_margins(
    y_labels: &[String],
    cb_ticks: &[(f64, String)],
) -> (f64, f64, f64, f64) {
    let max_y_tick_w = y_labels
        .iter()
        .map(|l| estimate_text_width(l, TICK_FONT, false))
        .fold(18.0_f64, f64::max);
    let max_cb_tick_w = cb_ticks
        .iter()
        .map(|(_, l)| estimate_text_width(l, CB_TICK_FONT, false))
        .fold(22.0_f64, f64::max);
    // Left: rotated y title band + gap + y tick labels + tick pad.
    let left_margin =
        (Y_TITLE_BAND + AXIS_LABEL_GAP + max_y_tick_w + Y_TICK_TEXT_PAD).ceil();
    // Right: bar gap + bar + tick pad + tick labels + gap + rotated colorbar title band.
    let right_margin = (CB_GAP
        + CB_WIDTH
        + CB_TICK_TEXT_PAD
        + max_cb_tick_w
        + CB_LABEL_GAP
        + CB_TITLE_BAND)
        .ceil();
    (left_margin, right_margin, max_y_tick_w, max_cb_tick_w)
}

/// Emits SVG header, 32-stop vertical colorbar `<linearGradient>`, plot `<clipPath>`, and titles.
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
    let title_fs = fit_font_size(spec.title, TITLE_FONT, FONT_MIN, max_hdr_w, true);
    let _ = writeln!(
        svg,
        r##"    </linearGradient>
    <clipPath id="{clip_id}">
      <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}"/>
    </clipPath>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{cx:.2}" y="{TITLE_BASELINE:.1}" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
        px = layout.px,
        py = layout.py,
        pw = layout.pw,
        ph = layout.ph,
        font = SVG_FONT_STACK,
        title = render_svg_rich_text(spec.title, title_fs),
    );
    if !spec.subtitle.is_empty() {
        let sub_fs = fit_font_size(
            spec.subtitle,
            SUBTITLE_FONT,
            FONT_MIN - 3.0,
            max_hdr_w,
            false,
        );
        let _ = writeln!(
            svg,
            r##"    <text x="{cx:.2}" y="{SUBTITLE_BASELINE:.1}" text-anchor="middle" font-size="{sub_fs:.1}" font-weight="500" fill="#1e293b">{sub}</text>"##,
            sub = render_svg_rich_text(spec.subtitle, sub_fs),
        );
    }
}

/// Emits plot border, axis ticks and titles, colorbar ramp with ticks, and rotated colorbar title.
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
            ty = y_bot + X_TICK_LABEL_DY,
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
    let x_lbl_y = y_bot + X_TITLE_DY;
    let y_mid = py + 0.5 * ph;
    let y_lbl_x = px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 6.0;
    let x_fs = fit_font_size(spec.x_label, AXIS_TITLE_FONT, FONT_MIN, pw + 40.0, true);
    let y_fs = fit_font_size(spec.y_label, AXIS_TITLE_FONT, FONT_MIN, ph + 24.0, true);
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
    for (frac, lbl) in &layout.cb_ticks {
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
    // Rotated title: its ascent (about 0.75 em) faces the tick labels.
    let cb_lbl_x = cb_x
        + CB_WIDTH
        + CB_TICK_TEXT_PAD
        + layout.max_cb_tick_w
        + CB_LABEL_GAP
        + 0.75 * CB_TITLE_FONT;
    let cb_fs = fit_font_size(
        spec.colorbar_label,
        CB_TITLE_FONT,
        FONT_MIN,
        ph + 24.0,
        true,
    );
    let _ = writeln!(
        svg,
        r##"    <text x="{cb_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{cb_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {cb_lbl_x:.2} {y_mid:.2})">{cbl}</text>
  </g>
</svg>"##,
        cbl = render_svg_rich_text(spec.colorbar_label, cb_fs),
    );
}

/// Fixed raster width in pixels for embedded `RZ` PNG heatmaps.
const RZ_PNG_W: usize = 320;
/// Fixed raster height in pixels for embedded `RZ` PNG heatmaps.
const RZ_PNG_H: usize = 240;

/// RFC 4648 standard base64 alphabet.
const B64_TABLE: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes raw bytes as standard RFC 4648 base64 with `=` padding.
fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let trip = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(
            B64_TABLE[usize::try_from((trip >> 18) & 0x3f).unwrap_or(0)],
        ));
        out.push(char::from(
            B64_TABLE[usize::try_from((trip >> 12) & 0x3f).unwrap_or(0)],
        ));
        out.push(if chunk.len() > 1 {
            char::from(B64_TABLE[usize::try_from((trip >> 6) & 0x3f).unwrap_or(0)])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(B64_TABLE[usize::try_from(trip & 0x3f).unwrap_or(0)])
        } else {
            '='
        });
    }
    out
}

/// Compresses an 8-bit pixel buffer as a lossless PNG (`Compression::Best`) and returns base64.
fn encode_png_base64(
    width: usize,
    height: usize,
    color_type: png::ColorType,
    pixels: &[u8],
) -> Result<String, VizError> {
    let w_u32 = u32::try_from(width)
        .map_err(|_| VizError::Render("PNG width overflow".to_owned()))?;
    let h_u32 = u32::try_from(height)
        .map_err(|_| VizError::Render("PNG height overflow".to_owned()))?;
    let mut buf = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buf, w_u32, h_u32);
        encoder.set_color(color_type);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Best);
        let mut writer = encoder
            .write_header()
            .map_err(|e| VizError::Render(format!("PNG header: {e}")))?;
        writer
            .write_image_data(pixels)
            .map_err(|e| VizError::Render(format!("PNG encode: {e}")))?;
    }
    Ok(encode_base64(&buf))
}

/// Nearest-cell samples a non-uniform `RZ` field onto a `320×240` RGB PNG encoded as base64.
///
/// Precomputes column/row bin indices once via binary search (`partition_point`) over sorted edges.
fn render_rz_png_base64(
    r_edges: &[f64],
    z_edges: &[f64],
    values: &[f64],
    layout: &HeatmapLayout,
    colormap: ColorMap,
) -> Result<String, VizError> {
    let nr = r_edges.len() - 1;
    let nz = z_edges.len() - 1;
    let r_lo = layout.x_lo;
    let r_span = layout.x_hi - r_lo;
    let z_lo = layout.y_lo;
    let z_hi = layout.y_hi;
    let z_span = z_hi - z_lo;

    let ir_cols: Vec<usize> = (0..RZ_PNG_W)
        .map(|ix| {
            let r_phys = r_lo
                + ((cast::usize_to_f64(ix) + 0.5) / cast::usize_to_f64(RZ_PNG_W))
                    * r_span;
            r_edges
                .partition_point(|&e| e <= r_phys)
                .saturating_sub(1)
                .min(nr - 1)
        })
        .collect();
    let iz_rows: Vec<usize> = (0..RZ_PNG_H)
        .map(|iy| {
            let z_phys = z_hi
                - ((cast::usize_to_f64(iy) + 0.5) / cast::usize_to_f64(RZ_PNG_H))
                    * z_span;
            z_edges
                .partition_point(|&e| e <= z_phys)
                .saturating_sub(1)
                .min(nz - 1)
        })
        .collect();

    let mut pixels = Vec::with_capacity(RZ_PNG_W * RZ_PNG_H * 3);
    for &iz in &iz_rows {
        let row_off = iz * nr;
        for &ir in &ir_cols {
            let rgb =
                sample_rgb(colormap, values[row_off + ir], layout.v_lo, layout.v_hi);
            pixels.extend_from_slice(&rgb);
        }
    }
    encode_png_base64(RZ_PNG_W, RZ_PNG_H, png::ColorType::Rgb, &pixels)
}

/// Emits row-wise run-length-merged `RZ` `<rect>` runs with `0.4` `px` overlap to hide seams.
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
            while end < nr
                && sample_rgb(colormap, values[iz * nr + end], v_lo, v_hi) == fill
            {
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
    write_rz_heatmap_svg_range(path, r_edges, z_edges, values, None, spec)
}

/// The explicit range when given (checked, and the values still validated), else the data range.
fn resolve_value_range(
    values: &[f64],
    value_range: Option<(f64, f64)>,
    colormap: ColorMap,
) -> Result<(f64, f64), VizError> {
    let data = compute_color_range(values, colormap)?;
    match value_range {
        Some((lo, hi)) if !lo.is_finite() || !hi.is_finite() || lo >= hi => {
            Err(VizError::InvalidData(format!(
                "explicit value_range ({lo}, {hi}) must be finite with lo < hi"
            )))
        }
        Some(range) => Ok(range),
        None => Ok(data),
    }
}

/// Same as [`write_rz_heatmap_svg`], with an optional explicit `(v_lo, v_hi)` color range, so
/// maps shown side by side (e.g. beginning and end of cycle) share one scale.
///
/// # Errors
/// Returns `VizError::InvalidData` if edges are not strictly ascending, values contain non-finite
/// entries or the range is invalid, or `VizError::Io` on file write failure.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass RZ SVG heatmap layout and raster rendering slightly exceeds 120 lines after 80-col wrapping"
)]
pub fn write_rz_heatmap_svg_range(
    path: &Path,
    r_edges: &[f64],
    z_edges: &[f64],
    values: &[f64],
    value_range: Option<(f64, f64)>,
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
    let (v_lo, v_hi) = resolve_value_range(values, value_range, spec.colormap)?;
    ensure_parent_dir(path)?;

    let (r_lo, r_hi, z_lo, z_hi) = (r_edges[0], r_edges[nr], z_edges[0], z_edges[nz]);
    let (y_ticks, y_step) = nice_ticks(z_lo, z_hi, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&z| format_tick_label(z, y_step))
        .collect();
    let cb_ticks = colorbar_ticks(v_lo, v_hi);
    let (left_margin, right_margin, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_ticks);
    let top_margin = if spec.subtitle.is_empty() {
        TOP_MARGIN_NO_SUB
    } else {
        TOP_MARGIN_WITH_SUB
    };
    let width = 760_usize;
    let height = if spec.subtitle.is_empty() {
        534_usize
    } else {
        560_usize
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
        cb_ticks,
        max_y_tick_w,
        max_cb_tick_w,
    };

    // Three rendering tiers: explicit cell borders emit individual rects, dense edgeless grids
    // (> 2,500 cells) embed a compact 320x240 base64 PNG, and smaller edgeless grids RLE-merge rows.
    let use_png = !spec.show_cell_edges && nr * nz > 2_500;
    let mut svg = String::with_capacity(if use_png {
        8192
    } else {
        values.len() * 64 + 4096
    });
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
        for iz in 0..nz {
            let z0 = z_edges[iz];
            let z1 = z_edges[iz + 1];
            let y_top = layout.py + layout.ph * (1.0 - (z1 - z_lo) / (z_hi - z_lo));
            let y_bot = layout.py + layout.ph * (1.0 - (z0 - z_lo) / (z_hi - z_lo));
            let rect_h = (y_bot - y_top).max(0.2);
            for ir in 0..nr {
                let r0 = r_edges[ir];
                let r1 = r_edges[ir + 1];
                let x0 = layout.px + layout.pw * ((r0 - r_lo) / (r_hi - r_lo));
                let x1 = layout.px + layout.pw * ((r1 - r_lo) / (r_hi - r_lo));
                let rect_w = (x1 - x0).max(0.2);
                let fill = hex_color(sample_rgb(
                    spec.colormap,
                    values[iz * nr + ir],
                    v_lo,
                    v_hi,
                ));
                let _ = writeln!(
                    svg,
                    r#"      <rect x="{x0:.2}" y="{y_top:.2}" width="{rect_w:.2}" height="{rect_h:.2}" fill="{fill}"/>"#
                );
            }
        }
    } else if use_png {
        let b64 = render_rz_png_base64(r_edges, z_edges, values, &layout, spec.colormap)?;
        let _ = writeln!(svg, r#"    <g clip-path="url(#clip_rz)">"#);
        let _ = writeln!(
            svg,
            r#"      <image x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>"#,
            px = layout.px,
            py = layout.py,
            pw = layout.pw,
            ph = layout.ph,
        );
    } else {
        let _ = writeln!(
            svg,
            r#"    <g clip-path="url(#clip_rz)" shape-rendering="crispEdges" stroke="none">"#
        );
        write_rz_rle_rows(&mut svg, &layout, r_edges, z_edges, values, spec.colormap);
    }
    let _ = writeln!(svg, "    </g>");

    write_axes_and_colorbar(&mut svg, &layout, "cbgrad_rz", spec);

    fs::write(path, svg)?;
    Ok(())
}

/// Validates fixed-arity polygon mesh arrays and returns 3%-padded `(x_lo, x_hi, y_lo, y_hi)`.
fn compute_polygon_bounds(
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    values: &[f64],
    region_ids: Option<&[usize]>,
) -> Result<(f64, f64, f64, f64), VizError> {
    if points_2d.is_empty() || verts_per_cell < 3 {
        return Err(VizError::InvalidData(
            "polygon heatmap requires non-empty points_2d and verts_per_cell >= 3"
                .to_owned(),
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

/// Emits boundary segments shared by exactly two cells with distinct `region_ids`.
fn write_polygon_region_interfaces(
    svg: &mut String,
    points_2d: &[[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &[u32],
    regs: &[usize],
    layout: &HeatmapLayout,
    scale: f64,
) {
    enum EdgeOwners {
        One(usize),
        Two(usize, usize),
        Many,
    }
    // Ordered map: interface lines are emitted in a deterministic `(u, v)` order, so repeated
    // renders of the same core produce byte-identical SVGs.
    let mut edge_owners: BTreeMap<(u32, u32), EdgeOwners> = BTreeMap::new();
    for cell_i in 0..regs.len() {
        let base = cell_i * verts_per_cell;
        let verts = &cell_vertices[base..base + verts_per_cell];
        for e in 0..verts_per_cell {
            let u = verts[e];
            let v = verts[(e + 1) % verts_per_cell];
            edge_owners
                .entry((u.min(v), u.max(v)))
                .and_modify(|o| {
                    *o = match *o {
                        EdgeOwners::One(a) => EdgeOwners::Two(a, cell_i),
                        EdgeOwners::Two(_, _) | EdgeOwners::Many => EdgeOwners::Many,
                    };
                })
                .or_insert(EdgeOwners::One(cell_i));
        }
    }
    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };
    for ((u, v), owners) in edge_owners {
        if let EdgeOwners::Two(a, b) = owners
            && regs[a] != regs[b]
        {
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

/// 2D signed edge function `(p - a) × (b - a)` (twice signed area of triangle `(a, b, p)`).
#[inline]
fn tri_edge(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Rasterizes one triangle into a 2× supersampled RGBA buffer over its floored/ceiled bbox.
///
/// Winding-invariant test accepts both CW and CCW triangles; a negative area-scaled slack lets
/// shared edges cover boundary subpixel centers so adjacent triangles never leave pinhole cracks.
fn rasterize_triangle_ss2(
    ss_buf: &mut [u8],
    ss_w: usize,
    ss_h: usize,
    tri: [[f64; 2]; 3],
    fill: [u8; 3],
) {
    let [p0, p1, p2] = tri;
    let area2 = tri_edge(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]).abs();
    let eps = -1.0e-4 * area2.max(1.0);
    let min_x = p0[0].min(p1[0]).min(p2[0]).floor();
    let max_x = p0[0].max(p1[0]).max(p2[0]).ceil();
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor();
    let max_y = p0[1].max(p1[1]).max(p2[1]).ceil();
    let ix0 = cast::f64_to_usize_nonneg(min_x).min(ss_w);
    let ix1 = cast::f64_to_usize_nonneg(max_x).min(ss_w);
    let iy0 = cast::f64_to_usize_nonneg(min_y).min(ss_h);
    let iy1 = cast::f64_to_usize_nonneg(max_y).min(ss_h);
    for iy in iy0..iy1 {
        let py = cast::usize_to_f64(iy) + 0.5;
        let row_off = iy * ss_w;
        for ix in ix0..ix1 {
            let px = cast::usize_to_f64(ix) + 0.5;
            let e0 = tri_edge(p0[0], p0[1], p1[0], p1[1], px, py);
            let e1 = tri_edge(p1[0], p1[1], p2[0], p2[1], px, py);
            let e2 = tri_edge(p2[0], p2[1], p0[0], p0[1], px, py);
            let inside = (e0 >= eps && e1 >= eps && e2 >= eps)
                || (e0 <= -eps && e1 <= -eps && e2 <= -eps);
            if inside {
                let dst = (row_off + ix) * 4;
                ss_buf[dst] = fill[0];
                ss_buf[dst + 1] = fill[1];
                ss_buf[dst + 2] = fill[2];
                ss_buf[dst + 3] = 255;
            }
        }
    }
}

/// Box-downsamples a 2× supersampled RGBA buffer to `(out_w, out_h)`, averaging covered subpixels.
///
/// RGB channels average only opaque hits to avoid dark fringes; alpha stores rounded coverage.
fn downsample_ss2_rgba(ss_buf: &[u8], out_w: usize, out_h: usize) -> Vec<u8> {
    let ss_w = out_w * 2;
    let mut out = vec![0_u8; out_w * out_h * 4];
    for oy in 0..out_h {
        let sy0 = oy * 2;
        for ox in 0..out_w {
            let sx0 = ox * 2;
            let mut r_sum = 0_u16;
            let mut g_sum = 0_u16;
            let mut b_sum = 0_u16;
            let mut cov = 0_u16;
            for dy in 0..2 {
                let row = (sy0 + dy) * ss_w;
                for dx in 0..2 {
                    let src = (row + sx0 + dx) * 4;
                    if ss_buf[src + 3] > 0 {
                        r_sum += u16::from(ss_buf[src]);
                        g_sum += u16::from(ss_buf[src + 1]);
                        b_sum += u16::from(ss_buf[src + 2]);
                        cov += 1;
                    }
                }
            }
            if let (Some(r), Some(g), Some(b)) = (
                r_sum.checked_div(cov),
                g_sum.checked_div(cov),
                b_sum.checked_div(cov),
            ) {
                let dst = (oy * out_w + ox) * 4;
                out[dst] = u8::try_from(r).unwrap_or(255);
                out[dst + 1] = u8::try_from(g).unwrap_or(255);
                out[dst + 2] = u8::try_from(b).unwrap_or(255);
                out[dst + 3] = u8::try_from((cov * 255 + 2) / 4).unwrap_or(255);
            }
        }
    }
    out
}

/// Borrowed view over fixed-arity polygon cells and their scalar values for rendering helpers.
struct PolygonCells<'a> {
    points_2d: &'a [[f64; 2]],
    verts_per_cell: usize,
    cell_vertices: &'a [u32],
    values: &'a [f64],
}

/// Fan-triangulates each convex cell into a 2× supersampled buffer, downsamples, and encodes PNG.
fn render_polygon_png_base64(
    cells: &PolygonCells<'_>,
    layout: &HeatmapLayout,
    scale: f64,
    colormap: ColorMap,
) -> Result<String, VizError> {
    let out_w = cast::f64_to_usize_nonneg(layout.pw.ceil()).max(1);
    let out_h = cast::f64_to_usize_nonneg(layout.ph.ceil()).max(1);
    let ss_w = out_w * 2;
    let ss_h = out_h * 2;
    let sx_scale = cast::usize_to_f64(ss_w) * scale / layout.pw;
    let sy_scale = cast::usize_to_f64(ss_h) / layout.ph;
    let map_ss = |p: [f64; 2]| -> [f64; 2] {
        [
            (p[0] - layout.x_lo) * sx_scale,
            (layout.ph - (p[1] - layout.y_lo) * scale) * sy_scale,
        ]
    };

    let mut ss_buf = vec![0_u8; ss_w * ss_h * 4];
    for (cell_i, &val) in cells.values.iter().enumerate() {
        let base = cell_i * cells.verts_per_cell;
        let fill = sample_rgb(colormap, val, layout.v_lo, layout.v_hi);
        let a = map_ss(cells.points_2d[cast::u32_to_usize(cells.cell_vertices[base])]);
        for k in 1..(cells.verts_per_cell - 1) {
            let b = map_ss(
                cells.points_2d[cast::u32_to_usize(cells.cell_vertices[base + k])],
            );
            let c = map_ss(
                cells.points_2d[cast::u32_to_usize(cells.cell_vertices[base + k + 1])],
            );
            rasterize_triangle_ss2(&mut ss_buf, ss_w, ss_h, [a, b, c], fill);
        }
    }
    let rgba = downsample_ss2_rgba(&ss_buf, out_w, out_h);
    encode_png_base64(out_w, out_h, png::ColorType::Rgba, &rgba)
}

/// Emits fixed-arity SVG `<polygon>` elements (same-color stroke hides cracks when edges are off).
fn write_vector_polygons(
    svg: &mut String,
    cells: &PolygonCells<'_>,
    layout: &HeatmapLayout,
    scale: f64,
    spec: &HeatmapSpec<'_>,
) {
    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };

    if spec.show_cell_edges {
        let (edge_w, edge_op) = if cells.values.len() >= 300 {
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
    for (cell_i, &val) in cells.values.iter().enumerate() {
        pts_buf.clear();
        let base = cell_i * cells.verts_per_cell;
        for (vi, &v_idx) in cells.cell_vertices[base..base + cells.verts_per_cell]
            .iter()
            .enumerate()
        {
            let [x, y] = cells.points_2d[cast::u32_to_usize(v_idx)];
            if vi > 0 {
                pts_buf.push(' ');
            }
            let _ = write!(pts_buf, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        let fill = hex_color(sample_rgb(spec.colormap, val, layout.v_lo, layout.v_hi));
        if spec.show_cell_edges {
            let _ = writeln!(svg, r#"      <polygon points="{pts_buf}" fill="{fill}"/>"#);
        } else {
            let _ = writeln!(
                svg,
                r#"      <polygon points="{pts_buf}" fill="{fill}" stroke="{fill}"/>"#
            );
        }
    }
}

/// 2D polygonal mesh descriptor passed to [`write_polygon_heatmap_svg_range`].
#[derive(Clone, Copy, Debug)]
pub struct PolygonMesh2d<'a> {
    /// Vertex 2D coordinates `[x, y]`.
    pub points_2d: &'a [[f64; 2]],
    /// Fixed number of vertices per polygon cell (`3` for triangles, `6` for hexagons).
    pub verts_per_cell: usize,
    /// Flat cell-vertex index array (`values.len() * verts_per_cell`).
    pub cell_vertices: &'a [u32],
}

/// Computes `(p_lo, vmax)` where `p_lo` is the `lower_q` empirical quantile (`0.0 <= lower_q < 1.0`),
/// preventing a small subset of cold boundary cells from compressing bulk interior contrast.
/// Falls back to `(vmin, vmax)` if the clamped range would collapse.
///
/// # Errors
/// Returns [`VizError::InvalidData`] if `values` is empty, contains non-finite values, or `lower_q` is out of `[0, 1)`.
pub fn quantile_lower_range(
    values: &[f64],
    lower_q: f64,
) -> Result<(f64, f64), VizError> {
    if values.is_empty() {
        return Err(VizError::InvalidData(
            "quantile range requires non-empty values".to_owned(),
        ));
    }
    if !lower_q.is_finite() || !(0.0..1.0).contains(&lower_q) {
        return Err(VizError::InvalidData(format!(
            "lower_q ({lower_q}) must lie in [0, 1)"
        )));
    }
    for &v in values {
        if !v.is_finite() {
            return Err(VizError::InvalidData(format!(
                "non-finite value in quantile range: {v}"
            )));
        }
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let max_i = sorted.len() - 1;
    let idx = cast::f64_to_usize_nonneg((lower_q * cast::usize_to_f64(max_i)).floor())
        .min(max_i);
    let (v_min, v_lo, v_hi) = (sorted[0], sorted[idx], sorted[max_i]);
    if (v_hi - v_lo).abs() <= 1.0e-12 * v_hi.abs().max(1.0) {
        Ok((v_min, v_hi))
    } else {
        Ok((v_lo, v_hi))
    }
}

/// Colorbar ticks as `(fraction along the bar from the bottom, label)`.
type CbTicks = Vec<(f64, String)>;

/// Resolves final `(v_lo, v_hi, cb_ticks)`, prepending `≤ v_lo` when lower clamping clips data.
fn resolve_polygon_color_bounds(
    values: &[f64],
    value_range: Option<(f64, f64)>,
    colormap: ColorMap,
) -> Result<(f64, f64, CbTicks), VizError> {
    let (data_min, data_max) = compute_color_range(values, colormap)?;
    let (v_lo, v_hi) = match value_range {
        Some((r_lo, r_hi)) => {
            if !r_lo.is_finite() || !r_hi.is_finite() || r_lo >= r_hi {
                return Err(VizError::InvalidData(format!(
                    "explicit value_range ({r_lo}, {r_hi}) must be finite with r_lo < r_hi"
                )));
            }
            (r_lo, r_hi)
        }
        None => (data_min, data_max),
    };
    let mut cb_ticks = colorbar_ticks(v_lo, v_hi);
    if v_lo > data_min + 1.0e-9 * (data_max - data_min).max(1.0) {
        // Clamped low end: label the bottom of the bar "≤ v_lo" and drop ticks it would touch.
        let step = cb_ticks
            .windows(2)
            .map(|w| w[1].0 - w[0].0)
            .fold(1.0_f64, f64::min);
        cb_ticks.retain(|(f, _)| *f > 0.45 * step);
        let (_, nice_step) = nice_ticks(v_lo, v_hi, 5);
        cb_ticks.insert(0, (0.0, format!("≤{}", format_tick_label(v_lo, nice_step))));
    }
    Ok((v_lo, v_hi, cb_ticks))
}

/// Renders an isotropic 1:1 polygonal 2D core map (hexagons `verts_per_cell = 6` or sub-triangles
/// `verts_per_cell = 3`) to a publication-grade vector SVG heatmap, with optional explicit
/// `(v_lo, v_hi)` colorbar clamping and optional `region_ids` boundary overlays.
///
/// # Errors
/// Returns `VizError::InvalidData` on mismatched vertex/cell arrays, invalid `value_range`,
/// out-of-bounds indices, or non-finite values, or `VizError::Io` on write failure.
pub fn write_polygon_heatmap_svg_range(
    path: &Path,
    mesh: &PolygonMesh2d<'_>,
    values: &[f64],
    region_ids: Option<&[usize]>,
    value_range: Option<(f64, f64)>,
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    let (points_2d, verts_per_cell, cell_vertices) =
        (mesh.points_2d, mesh.verts_per_cell, mesh.cell_vertices);
    let (dom_x0, dom_x1, dom_y0, dom_y1) = compute_polygon_bounds(
        points_2d,
        verts_per_cell,
        cell_vertices,
        values,
        region_ids,
    )?;
    let (v_lo, v_hi, cb_ticks) =
        resolve_polygon_color_bounds(values, value_range, spec.colormap)?;
    ensure_parent_dir(path)?;

    let (y_ticks, y_step) = nice_ticks(dom_y0, dom_y1, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let (left_margin, right_margin, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_ticks);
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
        cb_ticks,
        max_y_tick_w,
        max_cb_tick_w,
    };

    // Dense edgeless polygon meshes embed a 2x supersampled PNG to bound SVG size while keeping
    // region interface lines and axes as crisp vector geometry above it.
    let use_png = !spec.show_cell_edges && values.len() > 2_000;
    let mut svg = String::with_capacity(if use_png {
        8192
    } else {
        values.len() * 110 + 4096
    });
    write_svg_header_and_title(&mut svg, &layout, spec, "cbgrad_poly", "clip_poly");

    let cells = PolygonCells {
        points_2d,
        verts_per_cell,
        cell_vertices,
        values,
    };
    if use_png {
        let b64 = render_polygon_png_base64(&cells, &layout, scale, spec.colormap)?;
        let _ = writeln!(svg, r#"    <g clip-path="url(#clip_poly)">"#);
        let _ = writeln!(
            svg,
            r#"      <image x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>"#,
            px = layout.px,
            py = layout.py,
            pw = layout.pw,
            ph = layout.ph,
        );
    } else {
        write_vector_polygons(&mut svg, &cells, &layout, scale, spec);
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
    let mesh = PolygonMesh2d {
        points_2d,
        verts_per_cell,
        cell_vertices,
    };
    write_polygon_heatmap_svg_range(path, &mesh, values, region_ids, None, spec)
}

/// Optional text label placed inside a mixed-polygon region (e.g., `SCP` or `DIMEP`).
#[derive(Clone, Copy, Debug)]
pub struct PolygonLabel<'a> {
    /// Label anchor x coordinate in data units (`[cm]`).
    pub x: f64,
    /// Label anchor y coordinate in data units (`[cm]`).
    pub y: f64,
    /// Text string rendered centered at `(x, y)`.
    pub text: &'a str,
}

/// 2D variable-arity polygonal mesh descriptor passed to [`write_mixed_polygon_heatmap_svg_range`].
#[derive(Clone, Copy, Debug)]
pub struct MixedPolygonMesh2d<'a> {
    /// Vertex 2D coordinates `[x, y]`.
    pub points_2d: &'a [[f64; 2]],
    /// CSR offsets into `cell_vertices` (`len == n_cells + 1`, `cell_vert_offsets[0] == 0`).
    pub cell_vert_offsets: &'a [u32],
    /// Flat cell-vertex index array (`len == *cell_vert_offsets.last().unwrap()`).
    pub cell_vertices: &'a [u32],
}

/// Validates CSR mixed-polygon offsets (`>= 3` verts/cell) and returns 3%-padded bounding box.
fn compute_mixed_polygon_bounds(
    mesh: &MixedPolygonMesh2d<'_>,
    values: &[f64],
    region_ids: Option<&[usize]>,
) -> Result<(f64, f64, f64, f64), VizError> {
    if mesh.points_2d.is_empty() || values.is_empty() {
        return Err(VizError::InvalidData(
            "mixed polygon heatmap requires non-empty points_2d and values".to_owned(),
        ));
    }
    let n_cells = values.len();
    if mesh.cell_vert_offsets.len() != n_cells + 1 {
        return Err(VizError::InvalidData(format!(
            "cell_vert_offsets len ({}) != values len + 1 ({})",
            mesh.cell_vert_offsets.len(),
            n_cells + 1
        )));
    }
    if mesh.cell_vert_offsets[0] != 0 {
        return Err(VizError::InvalidData(
            "cell_vert_offsets[0] must be 0".to_owned(),
        ));
    }
    if let Some(regs) = region_ids
        && regs.len() != n_cells
    {
        return Err(VizError::InvalidData(format!(
            "region_ids len ({}) != values len ({n_cells})",
            regs.len()
        )));
    }
    for w in mesh.cell_vert_offsets.windows(2) {
        if w[1] < w[0] || (w[1] - w[0]) < 3 {
            return Err(VizError::InvalidData(
                "every mixed polygon cell must have >= 3 vertices".to_owned(),
            ));
        }
    }
    let last_off = cast::u32_to_usize(*mesh.cell_vert_offsets.last().unwrap_or(&0));
    if last_off != mesh.cell_vertices.len() {
        return Err(VizError::InvalidData(format!(
            "cell_vert_offsets tail ({last_off}) != cell_vertices len ({})",
            mesh.cell_vertices.len()
        )));
    }
    for &p in mesh.points_2d {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(VizError::InvalidData(
                "mixed polygon points_2d contains non-finite coordinate".to_owned(),
            ));
        }
    }
    let (mut x_lo, mut x_hi, mut y_lo, mut y_hi) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for &v_idx in mesh.cell_vertices {
        let i = cast::u32_to_usize(v_idx);
        if i >= mesh.points_2d.len() {
            return Err(VizError::InvalidData(format!(
                "mixed polygon vertex index {i} >= points_2d len {}",
                mesh.points_2d.len()
            )));
        }
        let [x, y] = mesh.points_2d[i];
        x_lo = x_lo.min(x);
        x_hi = x_hi.max(x);
        y_lo = y_lo.min(y);
        y_hi = y_hi.max(y);
    }
    let pad_x = 0.03 * (x_hi - x_lo).max(1.0e-12);
    let pad_y = 0.03 * (y_hi - y_lo).max(1.0e-12);
    Ok((x_lo - pad_x, x_hi + pad_x, y_lo - pad_y, y_hi + pad_y))
}

/// Emits variable-arity SVG `<polygon>` elements sliced via CSR `cell_vert_offsets`.
fn write_vector_mixed_polygons(
    svg: &mut String,
    mesh: &MixedPolygonMesh2d<'_>,
    values: &[f64],
    layout: &HeatmapLayout,
    scale: f64,
    spec: &HeatmapSpec<'_>,
) {
    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };
    if spec.show_cell_edges {
        let _ = writeln!(
            svg,
            r##"    <g clip-path="url(#clip_poly)" stroke="#1e293b" stroke-opacity="0.22" stroke-width="0.35" stroke-linejoin="round">"##
        );
    } else {
        let _ = writeln!(
            svg,
            r#"    <g clip-path="url(#clip_poly)" stroke-width="0.45" stroke-linejoin="round">"#
        );
    }
    let mut pts_buf = String::with_capacity(128);
    for (cell_i, &val) in values.iter().enumerate() {
        pts_buf.clear();
        let s = cast::u32_to_usize(mesh.cell_vert_offsets[cell_i]);
        let e = cast::u32_to_usize(mesh.cell_vert_offsets[cell_i + 1]);
        for (vi, &v_idx) in mesh.cell_vertices[s..e].iter().enumerate() {
            let [x, y] = mesh.points_2d[cast::u32_to_usize(v_idx)];
            if vi > 0 {
                pts_buf.push(' ');
            }
            let _ = write!(pts_buf, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        let fill = hex_color(sample_rgb(spec.colormap, val, layout.v_lo, layout.v_hi));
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
}

/// Quantizes a normalized direction or offset `[cm]` to `i64` for deterministic line bucketing.
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "quantizing normalized directions and line offsets in [cm] fits comfortably in i64"
)]
fn quantize_line_coord(v: f64, scale: f64) -> i64 {
    (v * scale).round() as i64
}

/// Computes twice the signed polygon area via shoelace sum (positive for CCW winding).
fn polygon_signed_double_area(points_2d: &[[f64; 2]], verts: &[u32]) -> f64 {
    let nv = verts.len();
    let mut sum = 0.0_f64;
    for k in 0..nv {
        let p0 = points_2d[cast::u32_to_usize(verts[k])];
        let p1 = points_2d[cast::u32_to_usize(verts[(k + 1) % nv])];
        sum += p0[0] * p1[1] - p1[0] * p0[1];
    }
    sum
}

/// Directed edge projected into a canonical line frame `(ux, uy, d)` over `[t_lo, t_hi]`.
struct LineSegmentProj {
    ux: f64,
    uy: f64,
    d: f64,
    sign: i32,
    t_lo: f64,
    t_hi: f64,
}

/// Projects edge `p0 -> p1` onto a canonical half-plane unit tangent `(ux, uy)` (`ux > 0`, or
/// `(0, 1)` if vertical), returning `None` for degenerate segments (`len <= 1e-12`).
///
/// `sign` (`+1`/`-1`) tracks whether `p0 -> p1` aligns with `(ux, uy)`, enabling opposite-edge
/// cancellation across arbitrary collinear subdivisions and T-junctions.
fn canonical_line_frame(p0: [f64; 2], p1: [f64; 2]) -> Option<LineSegmentProj> {
    let dx_raw = p1[0] - p0[0];
    let dy_raw = p1[1] - p0[1];
    let len = dx_raw.hypot(dy_raw);
    if len <= 1.0e-12 {
        return None;
    }
    let dx = dx_raw / len;
    let dy = dy_raw / len;
    let (ux, uy, sign) = if dx.abs() <= 1.0e-9 {
        (0.0, 1.0, if dy >= 0.0 { 1_i32 } else { -1_i32 })
    } else if dx > 0.0 {
        (dx, dy, 1_i32)
    } else {
        (-dx, -dy, -1_i32)
    };
    // Signed normal distance along n = (-uy, ux); midpoint averages tiny endpoint rounding drift.
    let d0 = -uy * p0[0] + ux * p0[1];
    let d1 = -uy * p1[0] + ux * p1[1];
    let d = f64::midpoint(d0, d1);
    let t0 = ux * p0[0] + uy * p0[1];
    let t1 = ux * p1[0] + uy * p1[1];
    Some(LineSegmentProj {
        ux,
        uy,
        d,
        sign,
        t_lo: t0.min(t1),
        t_hi: t0.max(t1),
    })
}

/// Quantized canonical line key `(ux * 1e6, uy * 1e6, d * 1e4)`.
type LineKey = (i64, i64, i64);
/// Collinear directed segment intervals `(t_lo, t_hi, sign)` along one canonical line.
type DirectedSegs = Vec<(f64, f64, i32)>;

/// Extracts clean inter-region boundary lines across variable-arity polygons including T-junctions.
///
/// Projects CCW-oriented cell edges into `(region_id, LineKey)` buckets, sweeps sorted endpoint
/// events to cancel opposing internal edges (`bal == 0`), then merges surviving collinear intervals
/// and emits them in deterministic `BTreeMap` order.
fn write_mixed_polygon_region_interfaces(
    svg: &mut String,
    mesh: &MixedPolygonMesh2d<'_>,
    regs: &[usize],
    layout: &HeatmapLayout,
    scale: f64,
) {
    // Accumulate CCW-directed edges per `(region_id, canonical_line)` so shared internal edges
    // (including T-junctions where a pin edge splits across two rim segments) cancel to zero.
    let mut reg_lines: BTreeMap<(usize, LineKey), DirectedSegs> = BTreeMap::new();
    let mut line_frames: BTreeMap<LineKey, (f64, f64, f64)> = BTreeMap::new();

    for (cell_i, &reg) in regs.iter().enumerate() {
        let s = cast::u32_to_usize(mesh.cell_vert_offsets[cell_i]);
        let e = cast::u32_to_usize(mesh.cell_vert_offsets[cell_i + 1]);
        let verts = &mesh.cell_vertices[s..e];
        let nv = verts.len();
        let ccw = polygon_signed_double_area(mesh.points_2d, verts) >= 0.0;
        for k in 0..nv {
            let (u_idx, v_idx) = if ccw {
                (verts[k], verts[(k + 1) % nv])
            } else {
                (verts[(k + 1) % nv], verts[k])
            };
            let p0 = mesh.points_2d[cast::u32_to_usize(u_idx)];
            let p1 = mesh.points_2d[cast::u32_to_usize(v_idx)];
            if let Some(proj) = canonical_line_frame(p0, p1) {
                let key = (
                    quantize_line_coord(proj.ux, 1.0e6),
                    quantize_line_coord(proj.uy, 1.0e6),
                    quantize_line_coord(proj.d, 1.0e4),
                );
                line_frames.entry(key).or_insert((proj.ux, proj.uy, proj.d));
                reg_lines
                    .entry((reg, key))
                    .or_default()
                    .push((proj.t_lo, proj.t_hi, proj.sign));
            }
        }
    }

    let eps = 1.0e-4_f64;
    let mut surviving: BTreeMap<LineKey, Vec<(f64, f64)>> = BTreeMap::new();
    let mut events: Vec<(f64, i32)> = Vec::new();
    for ((_reg, key), segs) in reg_lines {
        events.clear();
        for (t_lo, t_hi, sign) in segs {
            events.push((t_lo, sign));
            events.push((t_hi, -sign));
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut idx = 0_usize;
        let mut bal = 0_i32;
        let mut prev_t = 0.0_f64;
        while idx < events.len() {
            let t0 = events[idx].0;
            let mut delta = events[idx].1;
            idx += 1;
            // Coalesce coincident events within `eps` before testing `bal != 0` so T-junction
            // splits and float rounding never emit spurious zero-width border slivers.
            while idx < events.len() && (events[idx].0 - t0) <= eps {
                delta += events[idx].1;
                idx += 1;
            }
            if bal != 0 && (t0 - prev_t) > eps {
                surviving.entry(key).or_default().push((prev_t, t0));
            }
            bal += delta;
            prev_t = t0;
        }
    }

    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };
    for (key, mut segs) in surviving {
        let Some(&(ux, uy, d)) = line_frames.get(&key) else {
            continue;
        };
        segs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(segs.len());
        for (ta, tb) in segs {
            if let Some(last) = merged.last_mut()
                && ta <= last.1 + eps
            {
                last.1 = last.1.max(tb);
            } else {
                merged.push((ta, tb));
            }
        }
        for (ta, tb) in merged {
            // Invert orthonormal frame: p = t * u + d * n with u = (ux, uy), n = (-uy, ux).
            let p0 = [ux * ta - uy * d, uy * ta + ux * d];
            let p1 = [ux * tb - uy * d, uy * tb + ux * d];
            let _ = writeln!(
                svg,
                r##"    <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-opacity="0.88" stroke-width="1.4" stroke-linecap="round"/>"##,
                map_x(p0[0]),
                map_y(p0[1]),
                map_x(p1[0]),
                map_y(p1[1])
            );
        }
    }
}

/// Emits centered, halo-stroked SVG region labels anchored at data coordinates `[cm]`.
fn write_mixed_polygon_labels(
    svg: &mut String,
    annotations: &[PolygonLabel<'_>],
    layout: &HeatmapLayout,
    scale: f64,
) {
    if annotations.is_empty() {
        return;
    }
    let map_x = |x: f64| -> f64 { layout.px + (x - layout.x_lo) * scale };
    let map_y = |y: f64| -> f64 { layout.py + layout.ph - (y - layout.y_lo) * scale };
    let _ = writeln!(svg, r#"    <g clip-path="url(#clip_poly)">"#);
    for lbl in annotations {
        let sx = map_x(lbl.x);
        let sy = map_y(lbl.y);
        let esc = crate::escape_xml(lbl.text);
        let _ = writeln!(
            svg,
            r##"      <text x="{sx:.2}" y="{sy:.2}" text-anchor="middle" dominant-baseline="central" font-size="18.0" font-weight="700" fill="#334155" paint-order="stroke" stroke="#f8fafc" stroke-width="3.0" stroke-linejoin="round">{esc}</text>"##
        );
    }
    let _ = writeln!(svg, "    </g>");
}

/// Renders an isotropic 1:1 variable-arity polygonal 2D map (hexagons, pentagons, quads,
/// triangles) to a publication-grade vector SVG heatmap, with `f64::NAN` rendered as no-data
/// grey, optional `region_ids` boundary outlines, explicit `value_range`, and region `annotations`.
///
/// # Errors
/// Returns `VizError::InvalidData` on mismatched CSR arrays, invalid `value_range`, out-of-bounds
/// indices, or non-finite coordinate values, or `VizError::Io` on write failure.
pub fn write_mixed_polygon_heatmap_svg_annotated(
    path: &Path,
    mesh: &MixedPolygonMesh2d<'_>,
    values: &[f64],
    region_ids: Option<&[usize]>,
    value_range: Option<(f64, f64)>,
    annotations: &[PolygonLabel<'_>],
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    let (dom_x0, dom_x1, dom_y0, dom_y1) =
        compute_mixed_polygon_bounds(mesh, values, region_ids)?;
    let (v_lo, v_hi, cb_ticks) =
        resolve_polygon_color_bounds(values, value_range, spec.colormap)?;
    ensure_parent_dir(path)?;

    let (y_ticks, y_step) = nice_ticks(dom_y0, dom_y1, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let (left_margin, right_margin, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_ticks);
    let top_margin = if spec.subtitle.is_empty() {
        TOP_MARGIN_NO_SUB
    } else {
        TOP_MARGIN_WITH_SUB
    };
    let (max_pw, max_ph) = (540.0_f64, 500.0_f64);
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
        cb_ticks,
        max_y_tick_w,
        max_cb_tick_w,
    };

    let mut svg = String::with_capacity(values.len() * 120 + 4096);
    write_svg_header_and_title(&mut svg, &layout, spec, "cbgrad_poly", "clip_poly");
    write_vector_mixed_polygons(&mut svg, mesh, values, &layout, scale, spec);
    if let Some(regs) = region_ids {
        write_mixed_polygon_region_interfaces(&mut svg, mesh, regs, &layout, scale);
    }
    write_mixed_polygon_labels(&mut svg, annotations, &layout, scale);
    write_axes_and_colorbar(&mut svg, &layout, "cbgrad_poly", spec);
    fs::write(path, svg)?;
    Ok(())
}

/// Renders an isotropic 1:1 variable-arity polygonal 2D map (hexagons, pentagons, quads,
/// triangles) to a publication-grade vector SVG heatmap, with `f64::NAN` rendered as no-data
/// grey and optional `region_ids` boundary outlines.
///
/// # Errors
/// Returns `VizError::InvalidData` on mismatched CSR arrays, invalid `value_range`, out-of-bounds
/// indices, or non-finite coordinate values, or `VizError::Io` on write failure.
pub fn write_mixed_polygon_heatmap_svg_range(
    path: &Path,
    mesh: &MixedPolygonMesh2d<'_>,
    values: &[f64],
    region_ids: Option<&[usize]>,
    value_range: Option<(f64, f64)>,
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    write_mixed_polygon_heatmap_svg_annotated(
        path,
        mesh,
        values,
        region_ids,
        value_range,
        &[],
        spec,
    )
}

/// Renders an isotropic 1:1 variable-arity polygonal 2D map to a vector SVG heatmap.
///
/// # Errors
/// Returns `VizError::InvalidData` or `VizError::Io` on invalid inputs or write errors.
pub fn write_mixed_polygon_heatmap_svg(
    path: &Path,
    mesh: &MixedPolygonMesh2d<'_>,
    values: &[f64],
    region_ids: Option<&[usize]>,
    spec: &HeatmapSpec<'_>,
) -> Result<(), VizError> {
    write_mixed_polygon_heatmap_svg_range(path, mesh, values, region_ids, None, spec)
}

/// Emits plot border, axis ticks/titles, and discrete categorical swatch legend (no gradient bar).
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
            ty = y_bot + X_TICK_LABEL_DY,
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
    let x_lbl_y = y_bot + X_TITLE_DY;
    let y_mid = py + 0.5 * ph;
    let y_lbl_x = px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 6.0;
    let x_fs = fit_font_size(
        spec.heatmap.x_label,
        AXIS_TITLE_FONT,
        FONT_MIN,
        pw + 40.0,
        true,
    );
    let y_fs = fit_font_size(
        spec.heatmap.y_label,
        AXIS_TITLE_FONT,
        FONT_MIN,
        ph + 24.0,
        true,
    );
    let _ = writeln!(
        svg,
        r##"    <text x="{x_mid:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="{x_fs:.1}" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="{y_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{y_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {y_lbl_x:.2} {y_mid:.2})">{yl}</text>"##,
        xl = render_svg_rich_text(spec.heatmap.x_label, x_fs),
        yl = render_svg_rich_text(spec.heatmap.y_label, y_fs),
    );
    let leg_x = px + pw + CB_GAP;
    let hdr_y = py + LEG_HEAD_FONT;
    let hdr_txt = render_svg_rich_text(spec.heatmap.colorbar_label, LEG_HEAD_FONT);
    let _ = writeln!(
        svg,
        r##"    <text x="{leg_x:.2}" y="{hdr_y:.2}" font-size="{LEG_HEAD_FONT:.1}" font-weight="700" fill="#0f172a">{hdr_txt}</text>"##
    );
    let n_items = spec.legend.len().max(1);
    let row_step =
        ((ph - 2.0 * LEG_HEAD_FONT) / cast::usize_to_f64(n_items)).clamp(32.0, 44.0);
    for (idx, &(rgb, label)) in spec.legend.iter().enumerate() {
        let ry = hdr_y + 14.0 + cast::usize_to_f64(idx) * row_step;
        let fill = hex_color(rgb);
        let tx = leg_x + LEG_SWATCH + 10.0;
        let ty = ry + 0.5 * LEG_SWATCH + 0.35 * LEG_ITEM_FONT;
        let lbl = render_svg_rich_text(label, LEG_ITEM_FONT);
        let _ = writeln!(
            svg,
            r##"    <rect x="{leg_x:.2}" y="{ry:.2}" width="{LEG_SWATCH:.1}" height="{LEG_SWATCH:.1}" rx="3" fill="{fill}" stroke="#0f172a" stroke-width="0.8"/>
    <text x="{tx:.2}" y="{ty:.2}" font-size="{LEG_ITEM_FONT:.1}" font-weight="500" fill="#0f172a">{lbl}</text>"##
        );
    }
    let _ = writeln!(svg, "  </g>\n</svg>");
}

/// Computes isotropic 1:1 `HeatmapLayout` and data-to-`px` scale sized for the swatch legend.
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
    let cb_ticks = colorbar_ticks(0.0, 1.0);
    let (left_margin, _, max_y_tick_w, max_cb_tick_w) =
        compute_horizontal_margins(&y_labels, &cb_ticks);
    let max_leg_w = spec
        .legend
        .iter()
        .map(|&(_, l)| LEG_SWATCH + 10.0 + estimate_text_width(l, LEG_ITEM_FONT, false))
        .chain(std::iter::once(estimate_text_width(
            spec.heatmap.colorbar_label,
            LEG_HEAD_FONT,
            true,
        )))
        .fold(90.0_f64, f64::max);
    let right_margin = (CB_GAP + max_leg_w + 16.0).ceil();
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
        cb_ticks,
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
#[allow(
    clippy::too_many_lines,
    reason = "single-pass categorical polygon SVG map builder slightly exceeds 120 lines after 80-col wrapping"
)]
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
        FONT_MIN,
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
    <text x="{cx:.2}" y="{TITLE_BASELINE:.1}" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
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
            FONT_MIN - 3.0,
            (canvas_w - 24.0).max(200.0),
            false,
        );
        let _ = writeln!(
            svg,
            r##"    <text x="{cx:.2}" y="{SUBTITLE_BASELINE:.1}" text-anchor="middle" font-size="{sub_fs:.1}" font-weight="500" fill="#1e293b">{sub}</text>"##,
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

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
        write_rz_heatmap_svg(&rz_path, &r_edges, &z_edges, &vals, &spec_rz)
            .expect("rz svg");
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
        assert_eq!(sample_rgb(ColorMap::Inferno, 0.0, 0.0, 1.0), [0, 0, 4]);
        assert_eq!(
            sample_rgb(ColorMap::Inferno, f64::NAN, 0.0, 1.0),
            NO_DATA_RGB
        );
        let c70 = sample_rgb(ColorMap::Inferno, 0.55, 0.0, 1.0);
        let c85 = sample_rgb(ColorMap::Inferno, 0.75, 0.0, 1.0);
        let c100 = sample_rgb(ColorMap::Inferno, 0.95, 0.0, 1.0);
        let rgb_dist2 = |a: [u8; 3], b: [u8; 3]| -> i32 {
            let dr = i32::from(a[0]) - i32::from(b[0]);
            let dg = i32::from(a[1]) - i32::from(b[1]);
            let db = i32::from(a[2]) - i32::from(b[2]);
            dr * dr + dg * dg + db * db
        };
        assert!(rgb_dist2(c70, c85) > 2_500);
        assert!(rgb_dist2(c85, c100) > 2_500);

        // Negative validation must fail before creating files
        let bad_path = dir.join("must_not_exist.svg");
        assert!(
            write_rz_heatmap_svg(
                &bad_path,
                &r_edges,
                &z_edges,
                &[f64::NAN; 12],
                &spec_rz
            )
            .is_err()
        );
        assert!(
            write_polygon_heatmap_svg(
                &bad_path,
                &pts,
                3,
                &verts,
                &[1.0],
                None,
                &spec_poly
            )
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
        assert!(fine_svg.contains(&format!(r#"font-size="{AXIS_TITLE_FONT:.1}""#)));
        assert!(fine_svg.contains(&format!(r#"font-size="{TICK_FONT:.1}""#)));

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
        write_categorical_polygon_map_svg(
            &cat_path,
            &cat_pts,
            3,
            &cat_verts,
            &[0, 1],
            &cat_spec,
        )
        .expect("cat svg");
        let cat_svg = fs::read_to_string(&cat_path).expect("read cat svg");
        assert!(!cat_svg.contains("<linearGradient"));
        assert!(cat_svg.contains("IC MOX") && cat_svg.contains("OC MOX"));

        // Ultra-fine 200x400 RZ heatmap stays compact (< 100 KiB embedded PNG) and preserves extrema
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
        assert!(ultra_svg.contains("data:image/png;base64,"));
        assert!(
            ultra_svg.len() < 100_000,
            "ultra SVG size {} should stay < 100 KB",
            ultra_svg.len()
        );

        fs::remove_dir_all(&dir).expect("cleanup fine heatmap temp dir");
    }

    #[test]
    fn dense_tri_grid_embeds_compact_png_with_vector_interfaces() {
        let dir = crate::unique_temp_dir("heatmap_dense_poly");
        let (nx, ny) = (40_usize, 30_usize);
        let mut g_pts = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            for ix in 0..=nx {
                g_pts.push([cast::usize_to_f64(ix), cast::usize_to_f64(iy)]);
            }
        }
        let n_tris = nx * ny * 2;
        let mut g_verts = Vec::with_capacity(n_tris * 3);
        let mut g_vals = Vec::with_capacity(n_tris);
        let mut g_regs = Vec::with_capacity(n_tris);
        for iy in 0..ny {
            for ix in 0..nx {
                let v00 = u32::try_from(iy * (nx + 1) + ix).expect("v00");
                let v10 = v00 + 1;
                let v01 = v00 + u32::try_from(nx + 1).expect("row stride");
                let v11 = v01 + 1;
                g_verts.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
                let val = cast::usize_to_f64(ix + iy);
                g_vals.extend_from_slice(&[val, val + 0.5]);
                let reg = usize::from(ix >= nx / 2);
                g_regs.extend_from_slice(&[reg, reg]);
            }
        }
        let dense_poly_path = dir.join("poly_dense.svg");
        let spec_dense_poly = HeatmapSpec {
            title: "Dense Tri Grid",
            subtitle: "2,400 triangles",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "val [-]",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        };
        write_polygon_heatmap_svg(
            &dense_poly_path,
            &g_pts,
            3,
            &g_verts,
            &g_vals,
            Some(&g_regs),
            &spec_dense_poly,
        )
        .expect("dense poly svg");
        let dense_svg = fs::read_to_string(&dense_poly_path).expect("read dense poly");
        assert!(dense_svg.contains("data:image/png;base64,"));
        assert!(dense_svg.contains("<line"));
        assert!(
            dense_svg.len() < 120_000,
            "dense poly SVG size {} should stay < 120 KB",
            dense_svg.len()
        );

        fs::remove_dir_all(&dir).expect("cleanup dense poly temp dir");
    }

    #[test]
    fn quantile_lower_range_clamps_cold_outliers_with_le_tick() {
        let dir = crate::unique_temp_dir("heatmap_quantile_clamp");
        let pts = [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [3.0, 1.0],
            [0.0, 2.0],
            [1.0, 2.0],
        ];
        let verts = [
            0_u32, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 4, 5, 9, 8, 5, 6, 9, 8,
        ];
        let vals = [790.0, 845.0, 860.0, 875.0, 890.0];
        let (v_lo, v_hi) = quantile_lower_range(&vals, 0.20).expect("quantile range");
        assert!((v_lo - 790.0).abs() < 1.0e-12);
        assert!((v_hi - 890.0).abs() < 1.0e-12);
        // 11-cell distribution with 2 cold outliers -> p20 (idx floor(0.20*10)=2) hits 845 K
        let vals11 = [
            790.0, 795.0, 845.0, 850.0, 855.0, 860.0, 865.0, 870.0, 875.0, 880.0, 890.0,
        ];
        let (q_lo, q_hi) = quantile_lower_range(&vals11, 0.20).expect("p20 range");
        assert!((q_lo - 845.0).abs() < 1.0e-12);
        assert!((q_hi - 890.0).abs() < 1.0e-12);

        let path = dir.join("clamped_poly.svg");
        let mesh = PolygonMesh2d {
            points_2d: &pts,
            verts_per_cell: 4,
            cell_vertices: &verts,
        };
        let spec = HeatmapSpec {
            title: "Quantile Clamped Inferno",
            subtitle: "p20-max spread",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "T [K]",
            colormap: ColorMap::Inferno,
            show_cell_edges: true,
        };
        write_polygon_heatmap_svg_range(
            &path,
            &mesh,
            &vals,
            None,
            Some((845.0, 890.0)),
            &spec,
        )
        .expect("clamped svg");
        let svg = fs::read_to_string(&path).expect("read clamped svg");
        assert!(svg.contains(">≤845<"));
        assert!(svg.contains("#000004"));
        assert!(svg.contains("#fcffa4"));
        fs::remove_dir_all(&dir).expect("cleanup quantile clamp dir");
    }

    #[test]
    fn mixed_polygon_heatmap_renders_hex_pentagon_quad_and_nan_mask() {
        let dir = crate::unique_temp_dir("heatmap_mixed");
        let pts = [
            [0.0, 0.0],
            [2.0, 0.0],
            [3.0, 1.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [-1.0, 1.0],
            [4.0, 0.0],
            [4.0, 2.0],
            [2.0, 3.0],
            [0.0, 3.0],
        ];
        // Cell 0: 6-gon, Cell 1: 5-gon (2-3-7-6-1), Cell 2: 4-gon (4-3-8-9), Cell 3: 3-gon (3-7-8)
        let offsets = [0_u32, 6, 11, 15, 18];
        let verts = [
            0_u32, 1, 2, 3, 4, 5, // hex
            1, 6, 7, 3, 2, // pentagon
            4, 3, 8, 9, // quad
            3, 7, 8, // triangle
        ];
        let mesh = MixedPolygonMesh2d {
            points_2d: &pts,
            cell_vert_offsets: &offsets,
            cell_vertices: &verts,
        };
        let regs = [0_usize, 1, 1, 2];

        let rdbu_path = dir.join("mixed_rdbu.svg");
        let rdbu_spec = HeatmapSpec {
            title: "Mixed Polygons RdBu",
            subtitle: "Hex, pentagon, quad, tri + NaN mask",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "Residual [%]",
            colormap: ColorMap::RdBu,
            show_cell_edges: true,
        };
        write_mixed_polygon_heatmap_svg(
            &rdbu_path,
            &mesh,
            &[-2.5, f64::NAN, 1.5, 4.0],
            Some(&regs),
            &rdbu_spec,
        )
        .expect("mixed rdbu svg");
        let rdbu_svg = fs::read_to_string(&rdbu_path).expect("read mixed rdbu svg");
        assert!(rdbu_svg.contains("<polygon"));
        assert!(rdbu_svg.contains(&hex_color(NO_DATA_RGB)));
        assert!(rdbu_svg.contains("stroke=\"#0f172a\""));
        assert!(rdbu_svg.contains("−4") || rdbu_svg.contains("−2"));

        let inf_path = dir.join("mixed_inferno.svg");
        let inf_spec = HeatmapSpec {
            colormap: ColorMap::Inferno,
            show_cell_edges: false,
            ..rdbu_spec
        };
        write_mixed_polygon_heatmap_svg_range(
            &inf_path,
            &mesh,
            &[10.0, f64::NAN, 25.0, 40.0],
            None,
            Some((15.0, 40.0)),
            &inf_spec,
        )
        .expect("mixed inferno range svg");
        let inf_svg = fs::read_to_string(&inf_path).expect("read mixed inferno svg");
        assert!(inf_svg.contains(">≤15<"));

        // Invalid CSR offsets must fail cleanly
        let bad_offsets = [0_u32, 2, 11, 15, 18];
        let bad_mesh = MixedPolygonMesh2d {
            points_2d: &pts,
            cell_vert_offsets: &bad_offsets,
            cell_vertices: &verts,
        };
        let bad_path = dir.join("bad.svg");
        assert!(
            write_mixed_polygon_heatmap_svg(
                &bad_path,
                &bad_mesh,
                &[1.0, 2.0, 3.0, 4.0],
                None,
                &inf_spec
            )
            .is_err()
        );
        assert!(!bad_path.exists());

        fs::remove_dir_all(&dir).expect("cleanup mixed heatmap dir");
    }

    #[test]
    fn mixed_polygon_region_interfaces_cancel_internal_t_junctions() {
        let dir = crate::unique_temp_dir("heatmap_tjunc");
        // [0, 2] x [0, 2] tiled by 3 cells all in region 0 with an internal T-junction at (1, 1):
        // Cell A: [0, 1] x [0, 2], Cell B: [1, 2] x [0, 1], Cell C: [1, 2] x [1, 2]
        let pts = [
            [0.0, 0.0], // 0
            [1.0, 0.0], // 1
            [1.0, 2.0], // 2
            [0.0, 2.0], // 3
            [2.0, 0.0], // 4
            [2.0, 1.0], // 5
            [1.0, 1.0], // 6
            [2.0, 2.0], // 7
        ];
        let offsets = [0_u32, 4, 8, 12];
        let verts = [
            0, 1, 2, 3, // A (CCW)
            1, 4, 5, 6, // B (CCW)
            6, 5, 7, 2, // C (CCW)
        ];
        let mesh = MixedPolygonMesh2d {
            points_2d: &pts,
            cell_vert_offsets: &offsets,
            cell_vertices: &verts,
        };
        let regs = [0_usize, 0, 0];
        let out = dir.join("tjunc.svg");
        let spec = HeatmapSpec {
            title: "T-Junction Cancellation",
            subtitle: "Outer boundary only",
            x_label: "x",
            y_label: "y",
            colorbar_label: "Val",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        };
        write_mixed_polygon_heatmap_svg_annotated(
            &out,
            &mesh,
            &[1.0, 2.0, 3.0],
            Some(&regs),
            None,
            &[PolygonLabel {
                x: 1.0,
                y: 1.0,
                text: "SCP",
            }],
            &spec,
        )
        .expect("tjunc svg");
        let svg = fs::read_to_string(&out).expect("read tjunc svg");
        let boundary_lines = svg
            .lines()
            .filter(|l| {
                l.contains("<line ")
                    && l.contains(r##"stroke="#0f172a" stroke-opacity="0.88""##)
            })
            .count();
        assert_eq!(boundary_lines, 4);
        assert!(svg.contains(">SCP<"));
        fs::remove_dir_all(&dir).expect("cleanup tjunc dir");
    }
}
