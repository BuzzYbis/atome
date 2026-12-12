//! 2D charts and core/pin visualization via pure-Rust vector SVG and `HiDPI` `plotters` PNG.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::{
    SVG_FONT_STACK, VizError, cast, ensure_parent_dir, escape_xml, estimate_text_width,
    fit_font_size, fit_nice_x_ticks, format_tick_label, nice_ticks, render_svg_rich_text,
    strip_rich_text_plain,
};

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

#[derive(Clone, Copy)]
struct ChartBounds {
    x: (f64, f64),
    y: (f64, f64),
}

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
const BASE_CHART_HEIGHT: usize = 490;
const TITLE_FONT: f64 = 22.0;
const AXIS_TITLE_FONT: f64 = 18.5;
const TICK_FONT: f64 = 15.0;
const LEGEND_FONT: f64 = 17.0;

const TICK_LEN: f64 = 6.0;
const Y_TICK_TEXT_PAD: f64 = 12.0;
const AXIS_LABEL_GAP: f64 = 13.0;
const BOTTOM_MARGIN: f64 = 62.0;
const LEGEND_SWATCH_W: f64 = 26.0;
const LEGEND_SWATCH_GAP: f64 = 8.0;
const LEGEND_ITEM_GAP: f64 = 24.0;
const LEGEND_ROW_H: f64 = 28.0;
const LEGEND_TOP_Y: f64 = 40.0;

struct LegendRow {
    items: Vec<(usize, f64)>,
    total_w: f64,
}

struct LegendLayout {
    font_size: f64,
    rows: Vec<LegendRow>,
    box_y: f64,
    box_h: f64,
}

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

fn layout_chart_legend(pw: f64, series: &[LineSeriesSpec<'_>]) -> LegendLayout {
    let inner_w = (pw - 24.0).max(160.0);
    let max_lbl_space = (inner_w - LEGEND_SWATCH_W - LEGEND_SWATCH_GAP).max(80.0);
    let font_size = series
        .iter()
        .map(|s| fit_font_size(s.label, LEGEND_FONT, 12.5, max_lbl_space, true))
        .fold(LEGEND_FONT, f64::min);

    let mut rows: Vec<LegendRow> = Vec::new();
    let mut cur_items: Vec<(usize, f64)> = Vec::new();
    let mut cur_w = 0.0_f64;

    for (idx, s) in series.iter().enumerate() {
        let item_w =
            LEGEND_SWATCH_W + LEGEND_SWATCH_GAP + estimate_text_width(s.label, font_size, true);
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

fn build_chart_layout(
    bounds: ChartBounds,
    series: &[LineSeriesSpec<'_>],
    show_legend: bool,
) -> ChartLayout {
    let (x_lo, x_hi) = bounds.x;
    let (mut y_lo, mut y_hi) = bounds.y;
    let y_pad = 0.05 * (y_hi - y_lo);
    if y_lo >= 0.0 && y_lo - y_pad < 0.0 {
        y_lo = 0.0;
    } else {
        y_lo -= y_pad;
    }
    y_hi += y_pad;

    let (y_ticks, y_step) = nice_ticks(y_lo, y_hi, 6);
    let y_labels: Vec<String> = y_ticks
        .iter()
        .map(|&y| format_tick_label(y, y_step))
        .collect();
    let max_y_tick_w = y_labels
        .iter()
        .map(|l| estimate_text_width(l, TICK_FONT, false))
        .fold(20.0_f64, f64::max);
    let px = (31.0 + AXIS_LABEL_GAP + max_y_tick_w + Y_TICK_TEXT_PAD).ceil();

    let w_f = cast::usize_to_f64(CHART_WIDTH);
    let provisional_pw = (w_f - px - 24.0).max(260.0);
    let (prov_xt, prov_xl) = fit_nice_x_ticks(x_lo, x_hi, provisional_pw, TICK_FONT, 7);
    let right_overhang = prov_xt
        .iter()
        .zip(&prov_xl)
        .map(|(&xt, lbl)| {
            let frac = (xt - x_lo) / (x_hi - x_lo);
            let half_w = 0.5 * estimate_text_width(lbl, TICK_FONT, false);
            (half_w - (1.0 - frac) * provisional_pw).max(0.0)
        })
        .fold(0.0_f64, f64::max);
    let right_margin = (right_overhang + 12.0).max(20.0).ceil();
    let pw = (w_f - px - right_margin).max(260.0);
    let (x_ticks, x_labels) = fit_nice_x_ticks(x_lo, x_hi, pw, TICK_FONT, 7);

    let legend = if show_legend && !series.is_empty() {
        Some(layout_chart_legend(pw, series))
    } else {
        None
    };
    let (py, height) = if let Some(ref leg) = legend {
        let extra_rows = leg.rows.len().saturating_sub(1);
        let extra_h = cast::f64_to_usize_nonneg(LEGEND_ROW_H * cast::usize_to_f64(extra_rows));
        (leg.box_y + leg.box_h + 10.0, BASE_CHART_HEIGHT + extra_h)
    } else {
        (46.0_f64, BASE_CHART_HEIGHT)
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

fn write_chart_grid_and_ticks(svg: &mut String, layout: &ChartLayout) {
    let (px, py, pw, ph) = (layout.px, layout.py, layout.pw, layout.ph);
    let y_bot = py + ph;
    let x_right = px + pw;
    for (&xt, lbl) in layout.x_ticks.iter().zip(&layout.x_labels) {
        let sx = px + pw * ((xt - layout.x_lo) / (layout.x_hi - layout.x_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{py:.2}" x2="{sx:.2}" y2="{y_bot:.2}" stroke="#cbd5e1" stroke-opacity="0.75" stroke-width="1" stroke-dasharray="3,3"/>
    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t2 = y_bot + TICK_LEN,
            ty = y_bot + 23.0,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }
    for (&yt, lbl) in layout.y_ticks.iter().zip(&layout.y_labels) {
        let sy = py + ph * (1.0 - (yt - layout.y_lo) / (layout.y_hi - layout.y_lo));
        let _ = writeln!(
            svg,
            r##"    <line x1="{px:.2}" y1="{sy:.2}" x2="{x_right:.2}" y2="{sy:.2}" stroke="#cbd5e1" stroke-opacity="0.75" stroke-width="1" stroke-dasharray="3,3"/>
    <line x1="{t1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#0f172a" stroke-width="1.2"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="{TICK_FONT:.1}" font-weight="500" fill="#1e293b">{lbl}</text>"##,
            t1 = px - TICK_LEN,
            tx = px - Y_TICK_TEXT_PAD,
            lbl = render_svg_rich_text(lbl, TICK_FONT),
        );
    }
}

fn write_chart_legend(
    svg: &mut String,
    layout: &ChartLayout,
    legend: &LegendLayout,
    series: &[LineSeriesSpec<'_>],
    dashed: Option<&[bool]>,
) {
    let _ = writeln!(
        svg,
        r##"    <rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}" rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>"##,
        x = layout.px,
        y = legend.box_y,
        w = layout.pw,
        h = legend.box_h,
    );
    for (r_idx, row) in legend.rows.iter().enumerate() {
        let ry = legend.box_y + 4.0 + 0.5 * LEGEND_ROW_H + LEGEND_ROW_H * cast::usize_to_f64(r_idx);
        let mut cur_x = layout.px + 0.5 * (layout.pw - row.total_w);
        for &(s_idx, item_w) in &row.items {
            let s = &series[s_idx];
            let col = escape_xml(s.color);
            let lbl = render_svg_rich_text(s.label, legend.font_size);
            let x0 = cur_x;
            let x1 = cur_x + LEGEND_SWATCH_W;
            let xm = cur_x + 0.5 * LEGEND_SWATCH_W;
            let tx = cur_x + LEGEND_SWATCH_W + LEGEND_SWATCH_GAP;
            let fs = legend.font_size;
            let is_dashed = dashed.and_then(|d| d.get(s_idx).copied()).unwrap_or(false);
            let dash_attr = if is_dashed {
                r#" stroke-dasharray="6,4""#
            } else {
                ""
            };
            if !is_dashed && s.points.len() <= 35 {
                let _ = writeln!(
                    svg,
                    r##"    <line x1="{x0:.2}" y1="{ry:.2}" x2="{x1:.2}" y2="{ry:.2}" stroke="{col}" stroke-width="3"{dash_attr}/>
    <circle cx="{xm:.2}" cy="{ry:.2}" r="3.8" fill="#ffffff" stroke="{col}" stroke-width="2.1"/>
    <text x="{tx:.2}" y="{ry:.2}" dy="0.35em" font-size="{fs:.1}" font-weight="600" fill="#0f172a">{lbl}</text>"##,
                );
            } else {
                let _ = writeln!(
                    svg,
                    r##"    <line x1="{x0:.2}" y1="{ry:.2}" x2="{x1:.2}" y2="{ry:.2}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"{dash_attr}/>
    <text x="{tx:.2}" y="{ry:.2}" dy="0.35em" font-size="{fs:.1}" font-weight="600" fill="#0f172a">{lbl}</text>"##,
                );
            }
            cur_x += item_w + LEGEND_ITEM_GAP;
        }
    }
}

fn write_chart_series(
    svg: &mut String,
    layout: &ChartLayout,
    series: &[LineSeriesSpec<'_>],
    fill_first: bool,
    dashed: Option<&[bool]>,
) {
    let map_x = |x: f64| -> f64 {
        layout.px + layout.pw * ((x - layout.x_lo) / (layout.x_hi - layout.x_lo))
    };
    let map_y = |y: f64| -> f64 {
        layout.py + layout.ph * (1.0 - (y - layout.y_lo) / (layout.y_hi - layout.y_lo))
    };
    let y_base = layout.py + layout.ph;

    for (s_idx, s) in series.iter().enumerate() {
        let mut pts = String::with_capacity(s.points.len() * 18);
        for (i, &(x, y)) in s.points.iter().enumerate() {
            if i > 0 {
                pts.push(' ');
            }
            let _ = write!(pts, "{:.2},{:.2}", map_x(x), map_y(y));
        }
        if fill_first && s_idx == 0 && s.points.len() >= 2 {
            let x_first = map_x(s.points[0].0);
            let x_last = map_x(s.points[s.points.len() - 1].0);
            let _ = writeln!(
                svg,
                r#"    <polygon points="{x_first:.2},{y_base:.2} {pts} {x_last:.2},{y_base:.2}" fill="{col}" fill-opacity="0.09" stroke="none"/>"#,
                col = escape_xml(s.color),
            );
        }
        let is_dashed = dashed.and_then(|d| d.get(s_idx).copied()).unwrap_or(false);
        let (sw, dash_attr) = if is_dashed {
            ("2.6", r#" stroke-dasharray="10,6""#)
        } else {
            ("3.2", "")
        };
        let _ = writeln!(
            svg,
            r#"    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>"#,
            col = escape_xml(s.color),
        );
    }

    // Crisp plot border frame drawn beneath data markers
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#0f172a" stroke-width="1.4"/>"##,
        px = layout.px,
        py = layout.py,
        pw = layout.pw,
        ph = layout.ph,
    );

    for (s_idx, s) in series.iter().enumerate() {
        let is_dashed = dashed.and_then(|d| d.get(s_idx).copied()).unwrap_or(false);
        if is_dashed {
            continue;
        }
        let marker_style = if s.points.len() <= 20 {
            Some(("4.0", "2.2"))
        } else if s.points.len() <= 35 {
            Some(("2.8", "1.8"))
        } else {
            None
        };
        if let Some((r, sw)) = marker_style {
            let col = escape_xml(s.color);
            for &(x, y) in s.points {
                let _ = writeln!(
                    svg,
                    r##"    <circle cx="{:.2}" cy="{:.2}" r="{r}" fill="#ffffff" stroke="{col}" stroke-width="{sw}"/>"##,
                    map_x(x),
                    map_y(y),
                );
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "SVG renderer accepts title, axis labels, series, bounds, legend, fill, and dash options"
)]
fn render_svg_line_chart(
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[LineSeriesSpec<'_>],
    bounds: ChartBounds,
    show_legend: bool,
    fill_first: bool,
    dashed: Option<&[bool]>,
) -> String {
    let layout = build_chart_layout(bounds, series, show_legend);
    let w_f = cast::usize_to_f64(layout.width);
    // Long titles shrink down to 13 px instead of running off the 760 px canvas.
    let title_fs = fit_font_size(title, TITLE_FONT, 13.0, w_f - 28.0, true);
    let half_tw = 0.5 * estimate_text_width(title, title_fs, true);
    let plot_cx = layout.px + 0.5 * layout.pw;
    let min_cx = (14.0 + half_tw).min(0.5 * w_f);
    let max_cx = (w_f - 14.0 - half_tw).max(0.5 * w_f);
    let title_cx = plot_cx.clamp(min_cx, max_cx);

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{title_cx:.2}" y="28" text-anchor="middle" font-size="{title_fs:.1}" font-weight="700">{title}</text>"##,
        w = layout.width,
        h = layout.height,
        font = SVG_FONT_STACK,
        title = render_svg_rich_text(title, title_fs),
    );

    write_chart_grid_and_ticks(&mut svg, &layout);
    write_chart_series(&mut svg, &layout, series, fill_first, dashed);
    if let Some(ref leg) = layout.legend {
        write_chart_legend(&mut svg, &layout, leg, series, dashed);
    }

    // Axis titles tightly fitted to the plot axes
    let x_lbl_y = layout.py + layout.ph + 49.0;
    let y_mid = layout.py + 0.5 * layout.ph;
    let y_lbl_x = layout.px - Y_TICK_TEXT_PAD - layout.max_y_tick_w - AXIS_LABEL_GAP - 5.0;
    let x_fs = fit_font_size(x_label, AXIS_TITLE_FONT, 14.0, layout.pw + 40.0, true);
    let y_fs = fit_font_size(y_label, AXIS_TITLE_FONT, 14.0, layout.ph + 24.0, true);
    let _ = writeln!(
        svg,
        r##"    <text x="{plot_cx:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="{x_fs:.1}" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="{y_lbl_x:.2}" y="{y_mid:.2}" text-anchor="middle" font-size="{y_fs:.1}" font-weight="600" fill="#0f172a" transform="rotate(-90 {y_lbl_x:.2} {y_mid:.2})">{yl}</text>
  </g>
</svg>"##,
        xl = render_svg_rich_text(x_label, x_fs),
        yl = render_svg_rich_text(y_label, y_fs),
    );
    svg
}

/// Render a publication-grade 2D vector SVG line chart.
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
    let spec = [LineSeriesSpec {
        label: y_label,
        color: "#1d4ed8",
        points: series,
    }];
    let bounds = validate_multi_bounds(&spec)?;
    ensure_parent_dir(path)?;
    let svg = render_svg_line_chart(title, x_label, y_label, &spec, bounds, false, true, None);
    fs::write(path, svg)?;
    Ok(())
}

/// Render a publication-grade multi-series vector SVG line chart with legend.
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
    let bounds = validate_multi_bounds(series)?;
    ensure_parent_dir(path)?;
    let svg = render_svg_line_chart(title, x_label, y_label, series, bounds, true, false, None);
    fs::write(path, svg)?;
    Ok(())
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
    let bounds = validate_multi_bounds(series)?;
    ensure_parent_dir(path)?;
    let svg = render_svg_line_chart(
        title,
        x_label,
        y_label,
        series,
        bounds,
        true,
        false,
        Some(dashed),
    );
    fs::write(path, svg)?;
    Ok(())
}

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
    let accent = RGBColor(29, 78, 216);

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
                    .map(|&(x, y)| Circle::new((x, y), 5, WHITE.filled().stroke_width(2)))
                    .chain(series.iter().map(|&(x, y)| Circle::new((x, y), 5, accent))),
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
        color: "#1d4ed8",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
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
        assert!(svg.contains("<svg") && svg.contains("</svg>") && svg.contains("<polyline"));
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
        assert!(styled.contains(r#"stroke-dasharray="6,4""#));
        assert!(
            write_multi_line_chart_styled_svg(&dir.join("bad_len.svg"), "Bad", "x", "y", &[], &[])
                .is_err()
        );

        let bad_svg = dir.join("should_not_exist.svg");
        let bad_png = dir.join("should_not_exist.png");
        assert!(write_line_chart_svg(&bad_svg, "Bad", "x", "y", &[]).is_err());
        assert!(write_line_chart_png(&bad_png, "Bad", "x", "y", &[(0.0, f64::NAN)]).is_err());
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
        // 5 long series wrap across multiple legend rows, growing canvas height beyond BASE_CHART_HEIGHT
        assert!(
            !svg.contains(r#"height="490""#),
            "5 long series should wrap beyond 1 legend row"
        );
        assert!(svg.contains(r#"height="546""#) || svg.contains(r#"height="518""#));
        // Dense (>35 pts) curves render smoothly without dot clutter
        assert!(!svg.contains("<circle"));
        assert!(svg.contains(r#"font-size="18.5""#));
        assert!(svg.contains(r#"font-size="17.0""#));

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
        assert!(breeding_svg.contains(r#"height="490""#));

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
        assert!(styled_ref.contains(r#"stroke-dasharray="6,4""#));
        assert!(!styled_ref.contains("<circle"));
        fs::remove_dir_all(&dir).expect("cleanup ref temp dir");
    }
}
