//! 2D charts and core/pin visualization via pure-Rust vector SVG and HiDPI `plotters` PNG.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::{
    SVG_FONT_STACK, VizError, ensure_parent_dir, escape_xml, format_tick_label, nice_ticks,
};

/// Series descriptor for multi-curve SVG charts.
#[derive(Clone, Copy, Debug)]
pub struct LineSeriesSpec<'a> {
    pub label: &'a str,
    pub color: &'a str,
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

fn render_svg_line_chart(
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[LineSeriesSpec<'_>],
    bounds: ChartBounds,
    show_legend: bool,
    fill_first: bool,
) -> String {
    let width = 880_usize;
    let height = 500_usize;
    let has_legend = show_legend && !series.is_empty();
    let px = 92.0_f64;
    let py = if has_legend { 82.0_f64 } else { 62.0_f64 };
    let pw = 746.0_f64;
    let ph = if has_legend { 348.0_f64 } else { 368.0_f64 };
    let (x_lo, x_hi) = bounds.x;
    let (mut y_lo, mut y_hi) = bounds.y;
    let y_pad = 0.05 * (y_hi - y_lo);
    if y_lo >= 0.0 && y_lo - y_pad < 0.0 {
        y_lo = 0.0;
    } else {
        y_lo -= y_pad;
    }
    y_hi += y_pad;

    let map_x = |x: f64| -> f64 { px + pw * ((x - x_lo) / (x_hi - x_lo)) };
    let map_y = |y: f64| -> f64 { py + ph * (1.0 - (y - y_lo) / (y_hi - y_lo)) };

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  <g font-family="{font}" fill="#0f172a">
    <text x="{cx}" y="34" text-anchor="middle" font-size="18" font-weight="700">{title}</text>"##,
        font = SVG_FONT_STACK,
        cx = width / 2,
        title = escape_xml(title),
    );

    // Subtle dashed gridlines
    let (xticks, xstep) = nice_ticks(x_lo, x_hi, 7);
    let (yticks, ystep) = nice_ticks(y_lo, y_hi, 6);
    for &xt in &xticks {
        let sx = map_x(xt);
        let y_bot = py + ph;
        let lbl = format_tick_label(xt, xstep);
        let _ = writeln!(
            svg,
            r##"    <line x1="{sx:.2}" y1="{py:.2}" x2="{sx:.2}" y2="{y_bot:.2}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>
    <line x1="{sx:.2}" y1="{y_bot:.2}" x2="{sx:.2}" y2="{t2:.2}" stroke="#1e293b" stroke-width="1"/>
    <text x="{sx:.2}" y="{ty:.2}" text-anchor="middle" font-size="11.5" fill="#334155">{lbl}</text>"##,
            t2 = y_bot + 5.0,
            ty = y_bot + 21.0,
            lbl = escape_xml(&lbl),
        );
    }
    for &yt in &yticks {
        let sy = map_y(yt);
        let x_right = px + pw;
        let lbl = format_tick_label(yt, ystep);
        let _ = writeln!(
            svg,
            r##"    <line x1="{px:.2}" y1="{sy:.2}" x2="{x_right:.2}" y2="{sy:.2}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>
    <line x1="{t1:.2}" y1="{sy:.2}" x2="{px:.2}" y2="{sy:.2}" stroke="#1e293b" stroke-width="1"/>
    <text x="{tx:.2}" y="{sy:.2}" dy="0.35em" text-anchor="end" font-size="11.5" fill="#334155">{lbl}</text>"##,
            t1 = px - 5.0,
            tx = px - 10.0,
            lbl = escape_xml(&lbl),
        );
    }

    // Plot curves & markers
    let y_base = py + ph;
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
                r#"    <polygon points="{x_first:.2},{y_base:.2} {pts} {x_last:.2},{y_base:.2}" fill="{col}" fill-opacity="0.08" stroke="none"/>"#,
                col = escape_xml(s.color),
            );
        }
        let _ = writeln!(
            svg,
            r#"    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>"#,
            col = escape_xml(s.color),
        );
        if s.points.len() <= 80 {
            for &(x, y) in s.points {
                let _ = writeln!(
                    svg,
                    r##"    <circle cx="{:.2}" cy="{:.2}" r="3.6" fill="#ffffff" stroke="{}" stroke-width="2"/>"##,
                    map_x(x),
                    map_y(y),
                    escape_xml(s.color),
                );
            }
        }
    }

    // Crisp outer border frame
    let _ = writeln!(
        svg,
        r##"    <rect x="{px:.2}" y="{py:.2}" width="{pw:.2}" height="{ph:.2}" fill="none" stroke="#1e293b" stroke-width="1.2"/>"##
    );

    // Optional multi-series legend bar placed above the plot area so it never overlaps data
    if has_legend {
        let item_w = ((pw - 24.0) / (series.len() as f64)).min(195.0);
        let leg_w = 20.0 + item_w * (series.len() as f64);
        let leg_h = 24.0;
        let leg_x = px + (pw - leg_w) * 0.5;
        let leg_y = 48.0;
        let ry = leg_y + leg_h * 0.5;
        let _ = writeln!(
            svg,
            r##"    <rect x="{leg_x:.2}" y="{leg_y:.2}" width="{leg_w:.2}" height="{leg_h:.2}" rx="4" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>"##
        );
        for (idx, s) in series.iter().enumerate() {
            let ix = leg_x + 14.0 + item_w * (idx as f64);
            let _ = writeln!(
                svg,
                r##"    <line x1="{x0:.2}" y1="{ry:.2}" x2="{x1:.2}" y2="{ry:.2}" stroke="{col}" stroke-width="2.5"/>
    <circle cx="{xm:.2}" cy="{ry:.2}" r="3.2" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>
    <text x="{tx:.2}" y="{ry:.2}" dy="0.35em" font-size="11.5" font-weight="600" fill="#0f172a">{lbl}</text>"##,
                x0 = ix,
                x1 = ix + 22.0,
                xm = ix + 11.0,
                tx = ix + 30.0,
                col = escape_xml(s.color),
                lbl = escape_xml(s.label),
            );
        }
    }

    // Axis titles
    let x_mid = px + 0.5 * pw;
    let x_lbl_y = py + ph + 44.0;
    let y_mid = py + 0.5 * ph;
    let _ = writeln!(
        svg,
        r##"    <text x="{x_mid:.2}" y="{x_lbl_y:.2}" text-anchor="middle" font-size="13.5" font-weight="600" fill="#0f172a">{xl}</text>
    <text x="24" y="{y_mid:.2}" text-anchor="middle" font-size="13.5" font-weight="600" fill="#0f172a" transform="rotate(-90 24 {y_mid:.2})">{yl}</text>
  </g>
</svg>"##,
        xl = escape_xml(x_label),
        yl = escape_xml(y_label),
    );
    svg
}

/// Render a publication-grade 2D vector SVG line chart.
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
    let svg = render_svg_line_chart(title, x_label, y_label, &spec, bounds, false, true);
    fs::write(path, svg)?;
    Ok(())
}

/// Render a publication-grade multi-series vector SVG line chart with legend.
pub fn write_multi_line_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[LineSeriesSpec<'_>],
) -> Result<(), VizError> {
    let bounds = validate_multi_bounds(series)?;
    ensure_parent_dir(path)?;
    let svg = render_svg_line_chart(title, x_label, y_label, series, bounds, true, false);
    fs::write(path, svg)?;
    Ok(())
}

fn draw_line_chart_hidpi_png(
    root: DrawingArea<BitMapBackend<'_>, Shift>,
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
    let mut chart = ChartBuilder::on(&root)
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

/// Render a crisp 2x HiDPI (`1600x1000`) PNG line chart using `plotters`.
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
    draw_line_chart_hidpi_png(root, title, x_label, y_label, series, bounds)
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
}
