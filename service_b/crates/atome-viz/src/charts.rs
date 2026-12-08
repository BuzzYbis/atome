//! 2D charts and core/pin visualization via `plotters` (SVG and PNG outputs).

use std::fs;
use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::VizError;

fn ensure_parent_dir(path: &Path) -> Result<(), VizError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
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

fn validate_chart_bounds(series: &[(f64, f64)]) -> Result<ChartBounds, VizError> {
    if series.is_empty() {
        return Err(VizError::InvalidData(
            "chart series must not be empty".to_owned(),
        ));
    }
    Ok(ChartBounds {
        x: padded_bounds(series.iter().map(|&(x, _)| x))?,
        y: padded_bounds(series.iter().map(|&(_, y)| y))?,
    })
}

fn draw_line_chart<DB>(
    root: DrawingArea<DB, Shift>,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
    bounds: ChartBounds,
) -> Result<(), VizError>
where
    DB: DrawingBackend,
    DB::ErrorType: 'static,
{
    let (x_min, x_max) = bounds.x;
    let (y_min, y_max) = bounds.y;

    root.fill(&WHITE)
        .map_err(|e| VizError::Render(format!("{e:?}")))?;
    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 22))
        .margin(16)
        .x_label_area_size(40)
        .y_label_area_size(56)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    chart
        .configure_mesh()
        .x_desc(x_label)
        .y_desc(y_label)
        .draw()
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    chart
        .draw_series(LineSeries::new(series.iter().copied(), &BLACK))
        .map_err(|e| VizError::Render(format!("{e:?}")))?;

    root.present()
        .map_err(|e| VizError::Render(format!("{e:?}")))?;
    Ok(())
}

/// Render a 2D line chart to an SVG file using `plotters`.
pub fn write_line_chart_svg(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
) -> Result<(), VizError> {
    let bounds = validate_chart_bounds(series)?;
    ensure_parent_dir(path)?;
    let root = SVGBackend::new(path, (800, 500)).into_drawing_area();
    draw_line_chart(root, title, x_label, y_label, series, bounds)
}

/// Render a 2D line chart to a PNG file using `plotters`.
pub fn write_line_chart_png(
    path: &Path,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[(f64, f64)],
) -> Result<(), VizError> {
    let bounds = validate_chart_bounds(series)?;
    ensure_parent_dir(path)?;
    let root = BitMapBackend::new(path, (800, 500)).into_drawing_area();
    draw_line_chart(root, title, x_label, y_label, series, bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plotters_svg_and_png_smoke() {
        let dir = crate::unique_temp_dir("charts");
        let svg_path = dir.join("power.svg");
        let png_path = dir.join("power.png");
        let series = [
            (0.0, 1.0),
            (0.25, 1.15),
            (0.5, 1.42),
            (0.75, 1.28),
            (1.0, 1.05),
        ];

        write_line_chart_svg(&svg_path, "Relative Power", "t [s]", "P / P0", &series)
            .expect("svg render");
        write_line_chart_png(&png_path, "Relative Power", "t [s]", "P / P0", &series)
            .expect("png render");

        let svg = fs::read_to_string(&svg_path).expect("read svg");
        let png = fs::read(&png_path).expect("read png");
        assert!(svg.contains("<svg") && svg.contains("</svg>"));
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
