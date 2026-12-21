// SPDX-License-Identifier: MIT

//! 2D charts and core/pin visualization via pure-Rust vector SVG and `HiDPI` `plotters` PNG.
//!
//! Every SVG chart goes through one renderer (`render_chart_svg`) that draws lines, shaded
//! bands, empirical CDF staircases and vertical reference lines with the shared report
//! typography of the crate root, so all report figures keep the same legible style.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::{
    FONT_AXIS_TITLE, FONT_LEGEND, FONT_MIN, FONT_TICK, FONT_TITLE, GRID_STROKE,
    SERIES_COLORS, SVG_FONT_STACK, VizError, cast, ensure_parent_dir, escape_xml,
    estimate_text_width, fit_font_size, fit_nice_x_ticks, format_tick_label, nice_ticks,
    render_svg_rich_text, strip_rich_text_plain,
};

// - structures section                                                               - //

/// Series descriptor for multi-curve SVG charts.
#[derive(Clone, Copy, Debug)]
pub struct LineSeriesSpec<'a> {
    /// Legend label for this curve.
    pub label: &'a str,
    /// Hex or SVG CSS stroke color string.
    pub color: &'a str,
    /// Ordered `(x, y)` data points.
    pub points: &'a [(f64, f64)],
}

/// Shaded band between two curves sampled on shared abscissae (an uncertainty envelope).
#[derive(Clone, Copy, Debug)]
pub struct BandSpec<'a> {
    /// Legend label of the band.
    pub label: &'a str,
    /// Fill and edge color.
    pub color: &'a str,
    /// Abscissae shared by `lower` and `upper`.
    pub x: &'a [f64],
    /// Lower edge of the band.
    pub lower: &'a [f64],
    /// Upper edge of the band.
    pub upper: &'a [f64],
}

/// Vertical reference line across the plot (a nominal value or a tolerance bound).
#[derive(Clone, Copy, Debug)]
pub struct VLineSpec<'a> {
    /// Legend label; empty keeps the line out of the legend (e.g. the second of two bounds).
    pub label: &'a str,
    /// Stroke color.
    pub color: &'a str,
    /// Abscissa of the line.
    pub x: f64,
    /// Draw dashed instead of solid.
    pub dashed: bool,
}

/// Sample drawn as an empirical cumulative distribution function (a staircase).
#[derive(Clone, Copy, Debug)]
pub struct EcdfSpec<'a> {
    /// Legend label.
    pub label: &'a str,
    /// Stroke color.
    pub color: &'a str,
    /// Sample values, in any order.
    pub values: &'a [f64],
}

// - functions section                                                                - //

/// Computes finite `(min, max)` bounds across `vals`, padding degenerate constant series by ±10%.
fn padded_bounds(vals: impl Iterator<Item = f64>) -> Result<(f64, f64), VizError> {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for v in vals {
        if !v.is_finite() {
            return Err(VizError::InvalidData(format!(
                "non-finite chart coordinate: {v}"
            )));
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if min_v > max_v {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    let diff = max_v - min_v;
    if !diff.is_finite() {
        return Err(VizError::InvalidData(
            "chart coordinate range overflows finite f64".to_owned(),
        ));
    }
    if diff.abs() <= 1e-12 * min_v.abs().max(1.0) {
        let pad = min_v.abs().max(1.0) * 0.1;
        let lo = min_v - pad;
        let hi = max_v + pad;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(VizError::InvalidData(
                "chart padded bounds overflow finite f64".to_owned(),
            ));
        }
        Ok((lo, hi))
    } else {
        Ok((min_v, max_v))
    }
}

/// Finite `(min, max)` data extents along the horizontal and vertical axes.
#[derive(Clone, Copy)]
struct ChartBounds {
    x: (f64, f64),
    y: (f64, f64),
}

/// Validates that `series` and every curve are non-empty/finite and returns combined bounds.
fn validate_multi_bounds(series: &[LineSeriesSpec<'_>]) -> Result<ChartBounds, VizError> {
    if series.is_empty() || series.iter().any(|s| s.points.is_empty()) {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    Ok(ChartBounds {
        x: padded_bounds(series.iter().flat_map(|s| s.points.iter().map(|&(x, _)| x)))?,
        y: padded_bounds(series.iter().flat_map(|s| s.points.iter().map(|&(_, y)| y)))?,
    })
}

const CHART_WIDTH: usize = 760;
const BASE_CHART_HEIGHT: usize = 520;

const TICK_LEN: f64 = 8.0;
const Y_TICK_TEXT_PAD: f64 = 14.0;
const AXIS_LABEL_GAP: f64 = 14.0;
/// Room left of the y tick labels for the rotated y-axis title.
const Y_TITLE_BAND: f64 = 40.0;
const BOTTOM_MARGIN: f64 = 80.0;
const X_TICK_LABEL_DY: f64 = 31.0;
const X_TITLE_DY: f64 = 65.0;
const TITLE_BASELINE: f64 = 36.0;
const PLOT_TOP_NO_LEGEND: f64 = 58.0;
const LEGEND_SWATCH_W: f64 = 34.0;
const LEGEND_SWATCH_GAP: f64 = 10.0;
const LEGEND_ITEM_GAP: f64 = 30.0;
const LEGEND_ROW_H: f64 = 36.0;
const LEGEND_TOP_Y: f64 = 50.0;
/// Series drawn with at most this many points get point markers.
const MARKER_MAX_POINTS: usize = 35;

/// One drawable element of a chart.
#[derive(Clone, Copy)]
enum Mark<'a> {
    /// A polyline, optionally dashed, optionally with a light area fill down to the x axis.
    Line {
        spec: LineSeriesSpec<'a>,
        dashed: bool,
        fill: bool,
    },
    /// A shaded band between two curves.
    Band(BandSpec<'a>),
    /// A vertical reference line.
    VLine(VLineSpec<'a>),
    /// A staircase through sorted `(x, cumulative probability)` points.
    Steps {
        label: &'a str,
        color: &'a str,
        points: &'a [(f64, f64)],
    },
}

/// Legend swatch glyph shape matching the corresponding chart mark.
#[derive(Clone, Copy)]
enum Swatch {
    Line { dashed: bool, marker: bool },
    Band,
}

/// Resolved legend entry text, CSS stroke/fill color, and swatch glyph.
#[derive(Clone, Copy)]
struct LegendEntry<'a> {
    label: &'a str,
    color: &'a str,
    swatch: Swatch,
}

impl<'a> Mark<'a> {
    /// Builds the legend key descriptor; disables point markers for dashed or dense curves.
    fn legend_entry(&self) -> LegendEntry<'a> {
        match *self {
            Mark::Line { spec, dashed, .. } => LegendEntry {
                label: spec.label,
                color: spec.color,
                swatch: Swatch::Line {
                    dashed,
                    marker: !dashed && spec.points.len() <= MARKER_MAX_POINTS,
                },
            },
            Mark::Band(b) => LegendEntry {
                label: b.label,
                color: b.color,
                swatch: Swatch::Band,
            },
            Mark::VLine(v) => LegendEntry {
                label: v.label,
                color: v.color,
                swatch: Swatch::Line {
                    dashed: v.dashed,
                    marker: false,
                },
            },
            Mark::Steps { label, color, .. } => LegendEntry {
                label,
                color,
                swatch: Swatch::Line {
                    dashed: false,
                    marker: false,
                },
            },
        }
    }
}

/// Aggregates finite x/y extents over all `marks`, validating non-emptiness and band lengths.
fn marks_bounds(marks: &[Mark<'_>]) -> Result<ChartBounds, VizError> {
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for m in marks {
        match *m {
            Mark::Line { spec, .. } => {
                if spec.points.is_empty() {
                    return Err(VizError::InvalidData(
                        "chart series must not be empty".to_owned(),
                    ));
                }
                xs.extend(spec.points.iter().map(|&(x, _)| x));
                ys.extend(spec.points.iter().map(|&(_, y)| y));
            }
            Mark::Steps { points, .. } => {
                xs.extend(points.iter().map(|&(x, _)| x));
                ys.extend(points.iter().map(|&(_, y)| y));
            }
            Mark::Band(b) => {
                if b.x.len() < 2
                    || b.lower.len() != b.x.len()
                    || b.upper.len() != b.x.len()
                {
                    return Err(VizError::InvalidData(format!(
                        "band `{}` needs >= 2 abscissae and equal-length edges ({}, {}, {})",
                        b.label,
                        b.x.len(),
                        b.lower.len(),
                        b.upper.len()
                    )));
                }
                xs.extend_from_slice(b.x);
                ys.extend_from_slice(b.lower);
                ys.extend_from_slice(b.upper);
            }
            Mark::VLine(v) => xs.push(v.x),
        }
    }
    if ys.is_empty() {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    Ok(ChartBounds {
        x: padded_bounds(xs.into_iter())?,
        y: padded_bounds(ys.into_iter())?,
    })
}

/// One wrapped legend row holding `(entry_index, item_width_px)` pairs and total row width.
struct LegendRow {
    items: Vec<(usize, f64)>,
    total_w: f64,
}

/// Greedy row-wrapped legend geometry positioned above the plot box (`box_y`, `box_h` in SVG `px`).
struct LegendLayout {
    font_size: f64,
    rows: Vec<LegendRow>,
    box_y: f64,
    box_h: f64,
}

/// Resolved SVG canvas dimensions, plot rectangle (`px`, `py`, `pw`, `ph` in `px`), data bounds, and ticks.
struct ChartLayout {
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
    x_ticks: Vec<f64>,
    x_labels: Vec<String>,
    y_ticks: Vec<f64>,
    y_labels: Vec<String>,
    max_y_tick_w: f64,
    legend: Option<LegendLayout>,
}

/// Greedily wraps legend entries into rows inside `pw`, shrinking font uniformly if one label overflows.
fn layout_chart_legend(pw: f64, entries: &[LegendEntry<'_>]) -> LegendLayout {
    let inner_w = (pw - 24.0).max(160.0);
    let max_lbl_space = (inner_w - LEGEND_SWATCH_W - LEGEND_SWATCH_GAP).max(80.0);
    let font_size = entries
        .iter()
        .map(|e| fit_font_size(e.label, FONT_LEGEND, FONT_MIN - 2.0, max_lbl_space, true))
        .fold(FONT_LEGEND, f64::min);

    let mut rows: Vec<LegendRow> = Vec::new();
    let mut cur_items: Vec<(usize, f64)> = Vec::new();
    let mut cur_w = 0.0_f64;

    for (idx, e) in entries.iter().enumerate() {
        let item_w = LEGEND_SWATCH_W
            + LEGEND_SWATCH_GAP
            + estimate_text_width(e.label, font_size, true);
        let needed = if cur_items.is_empty() {
            item_w
        } else {
            cur_w + LEGEND_ITEM_GAP + item_w
        };
        if !cur_items.is_empty() && needed > inner_w {
            rows.push(LegendRow {
                items: cur_items,
                total_w: cur_w,
            });
            cur_items = vec![(idx, item_w)];
            cur_w = item_w;
        } else {
            cur_items.push((idx, item_w));
            cur_w = needed;
        }
    }
    if !cur_items.is_empty() {
        rows.push(LegendRow {
            items: cur_items,
            total_w: cur_w,
        });
    }
    let box_h = 8.0 + LEGEND_ROW_H * cast::usize_to_f64(rows.len().max(1));
    LegendLayout {
        font_size,
        rows,
        box_y: LEGEND_TOP_Y,
        box_h,
    }
}

/// Y axis snapped outward to the enclosing round ticks, so both ends of the axis carry a label
/// (a curve never runs below the lowest labelled value).
fn snapped_y_axis((lo0, hi0): (f64, f64)) -> (f64, f64, Vec<f64>, f64) {
    let span0 = hi0 - lo0;
    if !span0.is_finite() || span0 <= 0.0 {
        return (lo0, hi0, vec![lo0, hi0], 1.0);
    }
    let pad = 0.02 * span0;
    let lo = if lo0 >= 0.0 && lo0 - pad <= 0.0 {
        0.0
    } else {
        lo0 - pad
    };
    let hi = hi0 + pad;
    let (fallback, step) = nice_ticks(lo, hi, 6);
    if !step.is_finite() || step <= 0.0 {
        return (lo, hi, fallback, step);
    }
    // Tiny inward tolerance keeps exact-multiple endpoints from adding an extra empty tick interval.
    let k0_f = (lo / step + 1.0e-9).floor();
    let k1_f = (hi / step - 1.0e-9).ceil();
    if !k0_f.is_finite() || !k1_f.is_finite() || k1_f < k0_f {
        return (lo, hi, fallback, step);
    }
    let k0 = cast::f64_to_i64_trunc(k0_f);
    let k1 = cast::f64_to_i64_trunc(k1_f);
    if k1.saturating_sub(k0) > 64 {
        return (lo, hi, fallback, step);
    }
    let ticks: Vec<f64> = (k0..=k1)
        .map(|k| {
            let t = cast::i64_to_f64(k) * step;
            if t.abs() < 1.0e-12 * step { 0.0 } else { t }
        })
        .collect();
    (
        cast::i64_to_f64(k0) * step,
        cast::i64_to_f64(k1) * step,
        ticks,
        step,
    )
}

/// Computes plot geometry from y-tick label widths, right-edge x-tick overhang, and wrapped legend rows.
fn build_chart_layout(
    bounds: ChartBounds,
    entries: &[LegendEntry<'_>],
    y_fixed: Option<(f64, f64)>,
) -> ChartLayout {
    let (x_lo, x_hi) = bounds.x;
    let (y_lo, y_hi, y_ticks, y_step) = match y_fixed {
        Some((lo, hi)) => {
            let (t, step) = nice_ticks(lo, hi, 6);
            (lo, hi, t, step)
        }
        None => snapped_y_axis(bounds.y),
    };
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let max_y_tick_w = y_labels
        .iter()
        .map(|l| estimate_text_width(l, FONT_TICK, false))
        .fold(20.0_f64, f64::max);
    let px = (Y_TITLE_BAND + AXIS_LABEL_GAP + max_y_tick_w + Y_TICK_TEXT_PAD).ceil();

    let w_f = cast::usize_to_f64(CHART_WIDTH);
    // Two-pass x-tick layout: estimate overhang of the rightmost tick label before fixing `pw`.
    let provisional_pw = (w_f - px - 24.0).max(260.0);
    let (prov_xt, prov_xl) = fit_nice_x_ticks(x_lo, x_hi, provisional_pw, FONT_TICK, 7);
    let right_overhang = prov_xt
        .iter()
        .zip(&prov_xl)
        .map(|(&xt, lbl)| {
            let frac = (xt - x_lo) / (x_hi - x_lo);
            let half_w = 0.5 * estimate_text_width(lbl, FONT_TICK, false);
            (half_w - (1.0 - frac) * provisional_pw).max(0.0)
        })
        .fold(0.0_f64, f64::max);
    let right_margin = (right_overhang + 12.0).max(20.0).ceil();
    let pw = (w_f - px - right_margin).max(260.0);
    let (x_ticks, x_labels) = fit_nice_x_ticks(x_lo, x_hi, pw, FONT_TICK, 7);

    // A legend names two or more marks; a lone series is named by the title and axis.
    let legend = (entries.len() >= 2).then(|| layout_chart_legend(pw, entries));
    let (py, height) = if let Some(ref leg) = legend {
        let extra_rows = leg.rows.len().saturating_sub(1);
        let extra_h =
            cast::f64_to_usize_nonneg(LEGEND_ROW_H * cast::usize_to_f64(extra_rows));
        (leg.box_y + leg.box_h + 12.0, BASE_CHART_HEIGHT + extra_h)
    } else {
        (PLOT_TOP_NO_LEGEND, BASE_CHART_HEIGHT)
    };
    let ph = cast::usize_to_f64(height) - py - BOTTOM_MARGIN;

    ChartLayout {
        width: CHART_WIDTH,
        height,
        px,
        py,
        pw,
        ph,
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        x_ticks,
        x_labels,
        y_ticks,
        y_labels,
        max_y_tick_w,
        legend,
    }
}

/// Emits solid hairline gridlines, outer tick marks, and rich-text tick labels for both axes.
fn write_chart_grid_and_ticks(svg: &mut String, layout: &ChartLayout) {
    let (px, py, pw, ph) = (layout.px, layout.py, layout.pw, layout.ph);
    let y_bot = py + ph;
    let x_right = px + pw;
    for (&xt, lbl) in layout.x_ticks.iter().zip(&layout.x_labels) {
        let sx = px + pw * ((xt - layout.x_lo) / (layout.x_hi - layout.x_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{py:.2}" x2="{sx:.2}" y2="{y_bot:.2}" stroke="{GRID_STROKE}" stroke-width="1"/>
    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="{FONT_TICK:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t2 = y_bot + TICK_LEN,
            ty = y_bot + X_TICK_LABEL_DY,
            lbl = render_svg_rich_text(lbl, FONT_TICK),
        );
    }
    for (&yt, lbl) in layout.y_ticks.iter().zip(&layout.y_labels) {
        let sy = py + ph * (1.0 - (yt - layout.y_lo) / (layout.y_hi - layout.y_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{px:.2}" y1="{sy:.2}" x2="{x_right:.2}" y2="{sy:.2}" stroke="{GRID_STROKE}" stroke-width="1"/>
    <line x1="{t1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="{FONT_TICK:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t1 = px - TICK_LEN,
            tx = px - Y_TICK_TEXT_PAD,
            lbl = render_svg_rich_text(lbl, FONT_TICK),
        );
    }
}

/// Appends the path data of a × cross centred on `(cx, cy)` with half-arm `h` to `d`.
fn push_cross(d: &mut String, cx: f64, cy: f64, h: f64) {
    let _ = write!(
        d,
        "M{:.2},{:.2}L{:.2},{:.2}M{:.2},{:.2}L{:.2},{:.2}",
        cx - h,
        cy - h,
        cx + h,
        cy + h,
        cx - h,
        cy + h,
        cx + h,
        cy - h
    );
}

/// Draws × point markers: a white halo under each cross keeps it readable where its own line
/// runs through it, then the cross in the series colour. One path per layer per series.
fn write_cross_markers(svg: &mut String, d: &str, col: &str, sw: f64) {
    let _ = writeln!(
        svg,
        r##"    <path class="pt" d="{d}" fill="none" stroke="#ffffff" stroke-width="{halo:.1}" stroke-linecap="round"/>
    <path class="pt" d="{d}" fill="none" stroke="{col}" stroke-width="{sw:.1}" stroke-linecap="round"/>"##,
        halo = sw + 2.6,
    );
}

/// Emits a single legend swatch (translucent band rect, or line segment with optional cross marker).
fn write_legend_swatch(svg: &mut String, entry: &LegendEntry<'_>, x0: f64, ry: f64) {
    let col = escape_xml(entry.color);
    let x1 = x0 + LEGEND_SWATCH_W;
    match entry.swatch {
        Swatch::Band => {
            let _ = writeln!(
                svg,
                r#"    <rect x="{x0:.2}" y="{y:.2}" width="{LEGEND_SWATCH_W:.2}" height="16" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.4"/>"#,
                y = ry - 8.0,
            );
        }
        Swatch::Line { dashed, marker } => {
            let dash_attr = if dashed {
                r#" stroke-dasharray="7,4""#
            } else {
                ""
            };
            let _ = writeln!(
                svg,
                r#"    <line x1="{x0:.2}" y1="{ry:.2}" x2="{x1:.2}" y2="{ry:.2}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"{dash_attr}/>"#,
            );
            if marker {
                let mut d = String::with_capacity(64);
                push_cross(&mut d, x0 + 0.5 * LEGEND_SWATCH_W, ry, 6.0);
                write_cross_markers(svg, &d, &col, 2.6);
            }
        }
    }
}

/// Renders the framed legend box with horizontally centered wrapped rows above the plot area.
fn write_chart_legend(
    svg: &mut String,
    layout: &ChartLayout,
    legend: &LegendLayout,
    entries: &[LegendEntry<'_>],
) {
    let _ = writeln!(
        svg,
        r##"    <rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}" rx="4" fill="#f8fafc" stroke="{GRID_STROKE}" stroke-width="1.2"/>"##,
        x = layout.px,
        y = legend.box_y,
        w = layout.pw,
        h = legend.box_h,
    );
    let fs = legend.font_size;
    for (r_idx, row) in legend.rows.iter().enumerate() {
        let ry = legend.box_y
            + 4.0
            + 0.5 * LEGEND_ROW_H
            + LEGEND_ROW_H * cast::usize_to_f64(r_idx);
        let mut cur_x = layout.px + 0.5 * (layout.pw - row.total_w);
        for &(e_idx, item_w) in &row.items {
            let entry = &entries[e_idx];
            write_legend_swatch(svg, entry, cur_x, ry);
            let _ = writeln!(
                svg,
                r##"    <text x="{tx:.2}" y="{ry:.2}" dy="0.35em" font-size="{fs:.1}" font-weight="600" fill="#0f172a">{lbl}</text>"##,
                tx = cur_x + LEGEND_SWATCH_W + LEGEND_SWATCH_GAP,
                lbl = render_svg_rich_text(entry.label, fs),
            );
            cur_x += item_w + LEGEND_ITEM_GAP;
        }
    }
}

/// Linear data-to-SVG-`px` coordinate mapper with an inverted vertical axis.
struct Mapper {
    px: f64,
    py: f64,
    pw: f64,
    ph: f64,
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
}

impl Mapper {
    fn new(layout: &ChartLayout) -> Self {
        Self {
            px: layout.px,
            py: layout.py,
            pw: layout.pw,
            ph: layout.ph,
            x_lo: layout.x_lo,
            x_hi: layout.x_hi,
            y_lo: layout.y_lo,
            y_hi: layout.y_hi,
        }
    }
    fn x(&self, x: f64) -> f64 {
        self.px + self.pw * ((x - self.x_lo) / (self.x_hi - self.x_lo))
    }
    fn y(&self, y: f64) -> f64 {
        self.py + self.ph * (1.0 - (y - self.y_lo) / (self.y_hi - self.y_lo))
    }
    fn polyline(&self, pts: impl Iterator<Item = (f64, f64)>) -> String {
        let mut out = String::with_capacity(256);
        for (i, (x, y)) in pts.enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{:.2},{:.2}", self.x(x), self.y(y));
        }
        out
    }
}

/// Emits a translucent polygon envelope between `b.upper` and `b.lower` plus crisp edge strokes.
fn write_band(svg: &mut String, map: &Mapper, b: &BandSpec<'_>) {
    let upper = map.polyline(b.x.iter().copied().zip(b.upper.iter().copied()));
    // Reverse the lower edge so the closed polygon traces the perimeter without a bow-tie chord.
    let lower_rev = map.polyline(b.x.iter().copied().zip(b.lower.iter().copied()).rev());
    let lower = map.polyline(b.x.iter().copied().zip(b.lower.iter().copied()));
    let col = escape_xml(b.color);
    let _ = writeln!(
        svg,
        r#"    <polygon points="{upper} {lower_rev}" fill="{col}" fill-opacity="0.20" stroke="none"/>
    <polyline points="{upper}" fill="none" stroke="{col}" stroke-opacity="0.85" stroke-width="1.6"/>
    <polyline points="{lower}" fill="none" stroke="{col}" stroke-opacity="0.85" stroke-width="1.6"/>"#
    );
}

/// Emits a right-continuous ECDF staircase path spanning `[px, px + pw]` from `y = 0` to `y = 1`.
fn write_steps(svg: &mut String, map: &Mapper, color: &str, points: &[(f64, f64)]) {
    // Staircase: flat at 0 from the left edge, a riser at each sample, flat at 1 to the right edge.
    let mut d = format!("M{:.2},{:.2}", map.px, map.y(0.0));
    let mut prev_y = 0.0_f64;
    for &(x, y) in points {
        let _ = write!(
            d,
            " L{:.2},{:.2} L{:.2},{:.2}",
            map.x(x),
            map.y(prev_y),
            map.x(x),
            map.y(y)
        );
        prev_y = y;
    }
    let _ = write!(d, " L{:.2},{:.2}", map.px + map.pw, map.y(prev_y));
    let _ = writeln!(
        svg,
        r#"    <path d="{d}" fill="none" stroke="{col}" stroke-width="3.0" stroke-linejoin="miter"/>"#,
        col = escape_xml(color),
    );
}

/// Draws marks in painter's order: shaded bands, curves/steps/vlines, plot frame, then cross markers.
fn write_marks(svg: &mut String, layout: &ChartLayout, marks: &[Mark<'_>]) {
    let map = Mapper::new(layout);
    let y_base = layout.py + layout.ph;
    for m in marks {
        if let Mark::Band(b) = m {
            write_band(svg, &map, b);
        }
    }
    for m in marks {
        match *m {
            Mark::Line { spec, dashed, fill } => {
                let pts = map.polyline(spec.points.iter().copied());
                let col = escape_xml(spec.color);
                if fill && spec.points.len() >= 2 {
                    let x_first = map.x(spec.points[0].0);
                    let x_last = map.x(spec.points[spec.points.len() - 1].0);
                    let _ = writeln!(
                        svg,
                        r#"    <polygon points="{x_first:.2},{y_base:.2} {pts} {x_last:.2},{y_base:.2}" fill="{col}" fill-opacity="0.09" stroke="none"/>"#,
                    );
                }
                let (sw, dash_attr) = if dashed {
                    ("2.8", r#" stroke-dasharray="10,6""#)
                } else {
                    ("3.2", "")
                };
                let _ = writeln!(
                    svg,
                    r#"    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>"#,
                );
            }
            Mark::Steps { color, points, .. } => {
                write_steps(svg, &map, color, points);
            }
            Mark::VLine(v) => {
                let dash_attr = if v.dashed {
                    r#" stroke-dasharray="9,6""#
                } else {
                    ""
                };
                let _ = writeln!(
                    svg,
                    r#"    <line x1="{x:.2}" y1="{y0:.2}" x2="{x:.2}" y2="{y1:.2}" stroke="{col}" stroke-width="2.6"{dash_attr}/>"#,
                    x = map.x(v.x),
                    y0 = layout.py,
                    y1 = y_base,
                    col = escape_xml(v.color),
                );
            }
            Mark::Band(_) => {}
        }
    }

    // Plot frame beneath the point markers.
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#0f172a" stroke-width="1.4"/>"##,
        px = layout.px,
        py = layout.py,
        pw = layout.pw,
        ph = layout.ph,
    );

    for m in marks {
        let Mark::Line { spec, dashed, .. } = *m else {
            continue;
        };
        if dashed || spec.points.len() > MARKER_MAX_POINTS {
            continue;
        }
        let (h, sw) = if spec.points.len() <= 20 {
            (6.5, 2.6)
        } else {
            (5.0, 2.2)
        };
        let mut d = String::with_capacity(spec.points.len() * 48);
        for &(x, y) in spec.points {
            push_cross(&mut d, map.x(x), map.y(y), h);
        }
        write_cross_markers(svg, &d, &escape_xml(spec.color), sw);
    }
}

/// Titles of one chart.
struct ChartText<'a> {
    title: &'a str,
    x_label: &'a str,
    y_label: &'a str,
}

/// Explicit axis ranges; `None` keeps the default (data range on x, round-snapped range on y).
#[derive(Clone, Copy, Default)]
struct AxisRanges {
    x: Option<(f64, f64)>,
    y: Option<(f64, f64)>,
}

/// Renders `marks` into a complete SVG document. `axes.y` pins the y axis (e.g. `[0, 1]` for a
/// CDF); otherwise it snaps outward to round ticks around the data.
fn render_chart_svg(
    text: &ChartText<'_>,
    marks: &[Mark<'_>],
    axes: AxisRanges,
) -> Result<String, VizError> {
    let mut bounds = marks_bounds(marks)?;
    if let Some(x) = axes.x {
        bounds.x = x;
    }
    let y_fixed = axes.y;
    // Marks with an empty label (e.g. the second of two bound lines) stay out of the legend.
    let entries: Vec<LegendEntry<'_>> = marks
        .iter()
        .map(Mark::legend_entry)
        .filter(|e| !e.label.is_empty())
        .collect();
    let layout = build_chart_layout(bounds, &entries, y_fixed);
    let w_f = cast::usize_to_f64(layout.width);
    let title_fs = fit_font_size(text.title, FONT_TITLE, FONT_MIN, w_f - 28.0, true);
    let half_tw = 0.5 * estimate_text_width(text.title, title_fs, true);
    let plot_cx = layout.px + 0.5 * layout.pw;
    let min_cx = (14.0 + half_tw).min(0.5 * w_f);
    let max_cx = (w_f - 14.0 - half_tw).max(0.5 * w_f);
    let title_cx = plot_cx.clamp(min_cx, max_cx);

    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{title_cx:.2}" y="{TITLE_BASELINE:.1}" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
        w = layout.width,
        h = layout.height,
        font = SVG_FONT_STACK,
        title = render_svg_rich_text(text.title, title_fs),
    );

    write_chart_grid_and_ticks(&mut svg, &layout);
    write_marks(&mut svg, &layout, marks);
    if let Some(ref leg) = layout.legend {
        write_chart_legend(&mut svg, &layout, leg, &entries);
    }

    let x_lbl_y = layout.py + layout.ph + X_TITLE_DY;
    let y_mid = layout.py + 0.5 * layout.ph;
    let y_lbl_x =
        layout.px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 6.0;
    let x_fs = fit_font_size(
        text.x_label,
        FONT_AXIS_TITLE,
        FONT_MIN,
        layout.pw + 40.0,
        true,
    );
    // The rotated title may run past the plot ends into the free band left of the legend box.
    let y_fs = fit_font_size(
        text.y_label,
        FONT_AXIS_TITLE,
        FONT_MIN,
        layout.ph + 70.0,
        true,
    );
    let _ = writeln!(
        svg,
        r##"    <text x="{plot_cx:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="{x_fs:.1}" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="{y_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{y_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {y_lbl_x:.2} {y_mid:.2})">{yl}</text>
  </g>
</svg>"##,
        xl = render_svg_rich_text(text.x_label, x_fs),
        yl = render_svg_rich_text(text.y_label, y_fs),
    );
    Ok(svg)
}

/// Renders the SVG document in memory before creating parent directories or overwriting `path`.
fn write_chart_file(
    path: &Path,
    text: &ChartText<'_>,
    marks: &[Mark<'_>],
    axes: AxisRanges,
) -> Result<(), VizError> {
    // Render first: an invalid chart never creates or clobbers the file.
    let svg = render_chart_svg(text, marks, axes)?;
    ensure_parent_dir(path)?;
    fs::write(path, svg)?;
    Ok(())
}

/// Render a publication-grade 2D vector SVG line chart (one series, light area fill).
///
/// # Errors
/// Returns `VizError::InvalidData` if series data is empty/non-finite or `VizError::Io` on write failure.
pub fn write_line_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
) -> Result<(), VizError> {
    let marks = [Mark::Line {
        spec: LineSeriesSpec {
            label: y_label,
            color: SERIES_COLORS[0],
            points: series,
        },
        dashed: false,
        fill: true,
    }];
    let text = ChartText {
        title,
        x_label,
        y_label,
    };
    write_chart_file(path, &text, &marks, AxisRanges::default())
}

/// Render a publication-grade multi-series vector SVG line chart, with a legend from two series on.
///
/// # Errors
/// Returns `VizError::InvalidData` if series data is empty/non-finite or `VizError::Io` on write failure.
pub fn write_multi_line_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[LineSeriesSpec<'_>],
) -> Result<(), VizError> {
    if series.is_empty() {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    let marks: Vec<Mark<'_>> = series
        .iter()
        .map(|&spec| Mark::Line {
            spec,
            dashed: false,
            fill: false,
        })
        .collect();
    let text = ChartText {
        title,
        x_label,
        y_label,
    };
    write_chart_file(path, &text, &marks, AxisRanges::default())
}

/// Render a multi-series vector SVG line chart with per-series solid/dashed line styling.
///
/// # Errors
/// Returns `VizError::InvalidData` if `dashed.len() != series.len()` or data is invalid,
/// or `VizError::Io` on file write failure.
pub fn write_multi_line_chart_styled_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[LineSeriesSpec<'_>],
    dashed: &[bool],
) -> Result<(), VizError> {
    if dashed.len() != series.len() {
        return Err(VizError::InvalidData(format!(
            "dashed length {} != series length {}",
            dashed.len(),
            series.len()
        )));
    }
    if series.is_empty() {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    let marks: Vec<Mark<'_>> = series
        .iter()
        .zip(dashed)
        .map(|(&spec, &d)| Mark::Line {
            spec,
            dashed: d,
            fill: false,
        })
        .collect();
    let text = ChartText {
        title,
        x_label,
        y_label,
    };
    write_chart_file(path, &text, &marks, AxisRanges::default())
}

/// Render an envelope chart: a shaded `band` (e.g. a Wilks 95/95 envelope) with `lines` on top
/// (e.g. the ensemble mean and the nominal run).
///
/// # Errors
/// Returns `VizError::InvalidData` on mismatched band arrays or empty/non-finite data, or
/// `VizError::Io` on write failure.
pub fn write_band_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    band: &BandSpec<'_>,
    lines: &[LineSeriesSpec<'_>],
) -> Result<(), VizError> {
    let mut marks = vec![Mark::Band(*band)];
    marks.extend(lines.iter().map(|&spec| Mark::Line {
        spec,
        dashed: false,
        fill: false,
    }));
    let text = ChartText {
        title,
        x_label,
        y_label,
    };
    write_chart_file(path, &text, &marks, AxisRanges::default())
}

/// Render the empirical cumulative distribution of a sample as a staircase on a `[0, 1]`
/// probability axis, with vertical reference lines (e.g. the nominal value and 95/95 bounds).
///
/// # Errors
/// Returns `VizError::InvalidData` if the sample is empty or holds non-finite values, or
/// `VizError::Io` on write failure.
pub fn write_ecdf_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    sample: &EcdfSpec<'_>,
    refs: &[VLineSpec<'_>],
) -> Result<(), VizError> {
    if sample.values.is_empty() || sample.values.iter().any(|v| !v.is_finite()) {
        return Err(VizError::InvalidData(format!(
            "ECDF `{}` needs a non-empty finite sample",
            sample.label
        )));
    }
    let mut sorted = sample.values.to_vec();
    // `total_cmp` gives deterministic ordering across signed zeros after finiteness validation.
    sorted.sort_by(f64::total_cmp);
    let n = cast::usize_to_f64(sorted.len());
    let points: Vec<(f64, f64)> = sorted
        .iter()
        .enumerate()
        .map(|(i, &x)| (x, (cast::usize_to_f64(i) + 1.0) / n))
        .collect();
    let mut marks = vec![Mark::Steps {
        label: sample.label,
        color: sample.color,
        points: &points,
    }];
    marks.extend(refs.iter().map(|&v| Mark::VLine(v)));
    // Pad the x range so reference lines at the sample extremes (first-order Wilks bounds are
    // the sample minimum and maximum) stand clear of the plot frame.
    let (lo, hi) = refs
        .iter()
        .map(|r| r.x)
        .filter(|x| x.is_finite())
        .chain(sorted.iter().copied())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(x), b.max(x))
        });
    let pad = 0.05 * (hi - lo).max(1.0e-12 * hi.abs().max(1.0));
    let text = ChartText {
        title,
        x_label,
        y_label: "Cumulative probability",
    };
    let axes = AxisRanges {
        x: Some((lo - pad, hi + pad)),
        y: Some((0.0, 1.0)),
    };
    write_chart_file(path, &text, &marks, axes)
}

/// Draws a `1600×1000` `HiDPI` `plotters` PNG line chart with haloed `Cross` markers for `<= 80` points.
fn draw_line_chart_hidpi_png(
    root: &DrawingArea<BitMapBackend<'_>, Shift>,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
    bounds: ChartBounds,
) -> Result<(), VizError> {
    let (x_min, x_max) = bounds.x;
    let (y_min, y_max) = bounds.y;
    let accent = RGBColor(37, 99, 235);

    root.fill(&WHITE)
        .map_err(|e| VizError::Render(format!("{e:?}")))?;
    let mut chart = ChartBuilder::on(root)
        .caption(title, ("sans-serif", 36).into_font().style(FontStyle::Bold))
        .margin(28)
        .x_label_area_size(72)
        .y_label_area_size(116)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    chart
        .configure_mesh()
        .light_line_style(RGBAColor(226, 232, 240, 1.0))
        .bold_line_style(RGBAColor(203, 213, 225, 1.0))
        .axis_style(RGBColor(30, 41, 59))
        .label_style(("sans-serif", 22).into_font())
        .axis_desc_style(("sans-serif", 25).into_font().style(FontStyle::Bold))
        .x_desc(x_label)
        .y_desc(y_label)
        .draw()
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    chart
        .draw_series(LineSeries::new(
            series.iter().copied(),
            accent.stroke_width(3),
        ))
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    if series.len() <= 80 {
        chart
            .draw_series(
                series
                    .iter()
                    .map(|&(x, y)| Cross::new((x, y), 6, WHITE.stroke_width(5)))
                    .chain(
                        series
                            .iter()
                            .map(|&(x, y)| Cross::new((x, y), 6, accent.stroke_width(2))),
                    ),
            )
            .map_err(|e| VizError::Render(format!("{e:?}")))?;
    }

    root.present()
        .map_err(|e| VizError::Render(format!("{e:?}")))?;
    Ok(())
}

/// Render a crisp 2x `HiDPI` (`1600x1000`) PNG line chart using `plotters`.
///
/// # Errors
/// Returns `VizError::InvalidData` on invalid series, `VizError::Io` on directory failure, or
/// `VizError::Render` if `plotters` fails to draw/encode the PNG.
pub fn write_line_chart_png(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
) -> Result<(), VizError> {
    let spec = [LineSeriesSpec {
        label: y_label,
        color: SERIES_COLORS[0],
        points: series,
    }];
    let bounds = validate_multi_bounds(&spec)?;
    ensure_parent_dir(path)?;
    let root = BitMapBackend::new(path, (1600, 1000)).into_drawing_area();
    let plain_title = strip_rich_text_plain(title);
    let plain_x = strip_rich_text_plain(x_label);
    let plain_y = strip_rich_text_plain(y_label);
    draw_line_chart_hidpi_png(&root, &plain_title, &plain_x, &plain_y, series, bounds)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end smoke test covers SVG and HiDPI PNG chart outputs after 80-col wrapping"
    )]
    fn plotters_svg_and_png_smoke() {
        let dir = crate::unique_temp_dir("charts");
        let svg_path = dir.join("power.svg");
        let multi_path = dir.join("breeding.svg");
        let png_path = dir.join("power.png");
        let series = [
            (0.0, 1.0),
            (0.25, 1.15),
            (0.5, 1.42),
            (0.75, 1.28),
            (1.0, 1.05),
        ];
        let s2 = [
            (0.0, 1.18),
            (0.25, 1.16),
            (0.5, 1.15),
            (0.75, 1.14),
            (1.0, 1.13),
        ];

        write_line_chart_svg(&svg_path, "Relative Power", "t [s]", "P / P0", &series)
            .expect("svg render");
        write_multi_line_chart_svg(
            &multi_path,
            "Cycle Metrics",
            "t [d]",
            "Value",
            &[
                LineSeriesSpec {
                    label: "P/P0",
                    color: "#1d4ed8",
                    points: &series,
                },
                LineSeriesSpec {
                    label: "BR",
                    color: "#059669",
                    points: &s2,
                },
            ],
        )
        .expect("multi svg render");
        write_line_chart_png(&png_path, "Relative Power", "t [s]", "P / P0", &series)
            .expect("png render");

        let svg = fs::read_to_string(&svg_path).expect("read svg");
        let multi = fs::read_to_string(&multi_path).expect("read multi svg");
        let png = fs::read(&png_path).expect("read png");
        assert!(
            svg.contains("<svg") && svg.contains("</svg>") && svg.contains("<polyline")
        );
        assert!(multi.contains("P/P0") && multi.contains("BR"));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let styled_path = dir.join("styled.svg");
        write_multi_line_chart_styled_svg(
            &styled_path,
            "Styled Overlay",
            "t [s]",
            "Value",
            &[
                LineSeriesSpec {
                    label: "Solid",
                    color: "#1d4ed8",
                    points: &series,
                },
                LineSeriesSpec {
                    label: "Dashed",
                    color: "#dc2626",
                    points: &s2,
                },
            ],
            &[false, true],
        )
        .expect("styled svg render");
        let styled = fs::read_to_string(&styled_path).expect("read styled svg");
        assert!(styled.contains(r#"stroke-dasharray="10,6""#));
        assert!(styled.contains(r#"stroke-dasharray="7,4""#));
        assert!(
            write_multi_line_chart_styled_svg(
                &dir.join("bad_len.svg"),
                "Bad",
                "x",
                "y",
                &[],
                &[]
            )
            .is_err()
        );

        let bad_svg = dir.join("should_not_exist.svg");
        let bad_png = dir.join("should_not_exist.png");
        assert!(write_line_chart_svg(&bad_svg, "Bad", "x", "y", &[]).is_err());
        assert!(
            write_line_chart_png(&bad_png, "Bad", "x", "y", &[(0.0, f64::NAN)]).is_err()
        );
        assert!(
            write_line_chart_svg(
                &bad_svg,
                "Overflow",
                "x",
                "y",
                &[(-f64::MAX, 0.0), (f64::MAX, 1.0)]
            )
            .is_err()
        );
        assert!(
            !bad_svg.exists(),
            "SVG error path must not create/clobber file"
        );
        assert!(
            !bad_png.exists(),
            "PNG error path must not create/clobber file"
        );

        fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn multi_line_legend_wrapping_and_dense_curve_markers() {
        let dir = crate::unique_temp_dir("charts_legend");
        let wrap_path = dir.join("wrapped.svg");
        let dense_pts: Vec<(f64, f64)> = (0..49)
            .map(|i| {
                let x = 2.5 * cast::usize_to_f64(i);
                (x, 1.0 + 0.001 * x)
            })
            .collect();
        let specs = [
            LineSeriesSpec {
                label: "Inner Core MOX",
                color: "#1d4ed8",
                points: &dense_pts,
            },
            LineSeriesSpec {
                label: "Outer Core MOX",
                color: "#059669",
                points: &dense_pts,
            },
            LineSeriesSpec {
                label: "Radial Blanket U-238",
                color: "#dc2626",
                points: &dense_pts,
            },
            LineSeriesSpec {
                label: "Lower Axial Blanket",
                color: "#d97706",
                points: &dense_pts,
            },
            LineSeriesSpec {
                label: "Upper Axial Blanket",
                color: "#7c3aed",
                points: &dense_pts,
            },
        ];
        write_multi_line_chart_svg(
            &wrap_path,
            "Wrapped Multi-Series Legend",
            "Time [EFPD]",
            "Metric [-]",
            &specs,
        )
        .expect("wrapped legend render");
        let svg = fs::read_to_string(&wrap_path).expect("read wrapped svg");
        // 5 long series wrap across several legend rows, growing the canvas beyond BASE_CHART_HEIGHT
        assert!(
            !svg.contains(&format!(r#"height="{BASE_CHART_HEIGHT}""#)),
            "5 long series should wrap beyond 1 legend row"
        );
        // Dense (>35 pts) curves render smoothly without dot clutter
        assert!(!svg.contains(r#"class="pt""#));
        assert!(svg.contains(&format!(r#"font-size="{FONT_AXIS_TITLE:.1}""#)));
        assert!(svg.contains(&format!(r#"font-size="{FONT_TICK:.1}""#)));
        // Gridlines are solid hairlines, never dashed
        assert!(!svg.contains(r#"stroke-dasharray="3,3""#));

        // 3 breeding-style series fit cleanly in a single flush-aligned legend row (height = 490)
        let breeding_path = dir.join("breeding_single_row.svg");
        write_multi_line_chart_svg(
            &breeding_path,
            "Cycle Breeding Gain & Ratio Evolution",
            "Time [EFPD]",
            "Breeding Metric [-]",
            &[
                LineSeriesSpec {
                    label: "BR = 1+IBG+EBG",
                    color: "#1d4ed8",
                    points: &dense_pts,
                },
                LineSeriesSpec {
                    label: "EBG (Blanket)",
                    color: "#059669",
                    points: &dense_pts,
                },
                LineSeriesSpec {
                    label: "IBG (Core)",
                    color: "#dc2626",
                    points: &dense_pts,
                },
            ],
        )
        .expect("single-row breeding legend render");
        let breeding_svg = fs::read_to_string(&breeding_path).expect("read breeding svg");
        assert!(breeding_svg.contains("IBG (Core)") && breeding_svg.contains("<rect"));

        fs::remove_dir_all(&dir).expect("cleanup legend temp dir");
    }

    #[test]
    fn styled_dashed_reference_line_suppresses_markers() {
        let dir = crate::unique_temp_dir("charts_ref");
        let dense: Vec<(f64, f64)> = (0..40)
            .map(|i| {
                let t = cast::usize_to_f64(i) * 0.25;
                (t, (t * 0.4).sin())
            })
            .collect();
        let ref_path = dir.join("styled_ref.svg");
        write_multi_line_chart_styled_svg(
            &ref_path,
            "Dense With Reference Line",
            "t [ms]",
            "rho [pcm]",
            &[
                LineSeriesSpec {
                    label: "rho(t)",
                    color: "#1d4ed8",
                    points: &dense,
                },
                LineSeriesSpec {
                    label: "1.00 beta_eff",
                    color: "#dc2626",
                    points: &[(0.0, 0.5), (9.75, 0.5)],
                },
            ],
            &[false, true],
        )
        .expect("styled ref svg render");
        let styled_ref = fs::read_to_string(&ref_path).expect("read styled ref svg");
        assert!(styled_ref.contains(r#"stroke-dasharray="10,6""#));
        assert!(styled_ref.contains(r#"stroke-dasharray="7,4""#));
        assert!(!styled_ref.contains(r#"class="pt""#));
        fs::remove_dir_all(&dir).expect("cleanup ref temp dir");
    }

    #[test]
    fn single_series_has_no_legend_and_axis_snaps_to_round_ticks() {
        let dir = crate::unique_temp_dir("charts_single");
        let path = dir.join("single.svg");
        let pts = [(0.0, -0.42), (60.0, 0.4), (120.0, 1.09)];
        write_multi_line_chart_svg(
            &path,
            "One series",
            "t [d]",
            "metric [-]",
            &[LineSeriesSpec {
                label: "only",
                color: SERIES_COLORS[0],
                points: &pts,
            }],
        )
        .expect("single render");
        let svg = fs::read_to_string(&path).expect("read single");
        assert!(!svg.contains(">only<"), "a lone series carries no legend");
        // Sparse series get × cross markers, never circles.
        assert!(svg.contains(r#"class="pt""#) && !svg.contains("<circle"));
        // The y axis runs from -0.5 to 1.5: the lowest data point sits above a labelled tick.
        assert!(svg.contains(">−0.5<") && svg.contains(">1.5<"));
        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn band_and_ecdf_charts_render_envelopes_and_reference_lines() {
        let dir = crate::unique_temp_dir("charts_band");
        let x = [0.0, 1.0, 2.0, 3.0];
        let lo = [0.9, 1.0, 1.05, 1.07];
        let hi = [1.1, 1.3, 1.25, 1.2];
        let mean: Vec<(f64, f64)> = x
            .iter()
            .zip(lo.iter().zip(&hi))
            .map(|(&t, (&a, &b))| (t, f64::midpoint(a, b)))
            .collect();
        let band = BandSpec {
            label: "95/95 band",
            color: SERIES_COLORS[0],
            x: &x,
            lower: &lo,
            upper: &hi,
        };
        let mean_spec = LineSeriesSpec {
            label: "mean",
            color: "#1e3a8a",
            points: &mean,
        };
        let band_path = dir.join("band.svg");
        write_band_chart_svg(
            &band_path,
            "Envelope",
            "t [s]",
            "P [-]",
            &band,
            &[mean_spec],
        )
        .expect("band render");
        let svg = fs::read_to_string(&band_path).expect("read band");
        assert!(svg.contains(r#"fill-opacity="0.20""#) && svg.contains("95/95 band"));
        let short = BandSpec {
            lower: &lo[..2],
            ..band
        };
        assert!(
            write_band_chart_svg(&dir.join("bad.svg"), "Bad", "t", "y", &short, &[])
                .is_err()
        );

        let sample = [0.97, 0.95, 0.99, 1.01, 0.96];
        let ecdf_path = dir.join("ecdf.svg");
        write_ecdf_chart_svg(
            &ecdf_path,
            "ECDF",
            "k [-]",
            &EcdfSpec {
                label: "replicas",
                color: SERIES_COLORS[0],
                values: &sample,
            },
            &[
                VLineSpec {
                    label: "nominal",
                    color: "#0f172a",
                    x: 0.975,
                    dashed: true,
                },
                VLineSpec {
                    label: "95/95 bounds",
                    color: SERIES_COLORS[1],
                    x: 1.01,
                    dashed: false,
                },
            ],
        )
        .expect("ecdf render");
        let ecdf = fs::read_to_string(&ecdf_path).expect("read ecdf");
        assert!(ecdf.contains("<path d=\"M") && ecdf.contains("nominal"));
        assert!(ecdf.contains(">1.0<") && ecdf.contains(">0<"));
        assert!(
            write_ecdf_chart_svg(
                &dir.join("bad_ecdf.svg"),
                "Bad",
                "k",
                &EcdfSpec {
                    label: "x",
                    color: "#000000",
                    values: &[f64::NAN],
                },
                &[],
            )
            .is_err()
        );
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
