//! Hybrid visualization and telemetry export for Atome:
//! - `vtk`: pure-Rust `.vtu` + `.pvd` series writer for 3D `ParaView` cutaways and MP4 animations.
//! - `charts`: pure-Rust vector SVG line/multi-line charts and `HiDPI` `plotters` PNG outputs.
//! - `heatmap`: pure-Rust vector SVG 2D heatmaps for RZ `(r, z)` and hexagonal `(x, y)` cores.
//! - `telemetry`: synchronized 1D scalar `timeseries.csv` and `kinetics.csv` outputs.

use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-viz";

pub mod charts;
pub mod heatmap;
pub mod telemetry;
pub mod vtk;

/// Audited internal numeric conversions preserving `atome-viz`'s zero internal dependency policy.
pub(crate) mod cast {
    #[inline]
    pub(crate) fn usize_to_f64(x: usize) -> f64 {
        if let Ok(u) = u32::try_from(x) {
            return f64::from(u);
        }
        #[allow(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "exact for counts <= u32::MAX; large 64-bit counts round to nearest f64 for SVG coordinates"
        )]
        {
            x as f64
        }
    }

    #[inline]
    pub(crate) const fn u32_to_usize(x: u32) -> usize {
        const {
            assert!(usize::BITS >= 32, "atome-viz requires >= 32-bit usize");
        }
        #[allow(
            clippy::as_conversions,
            reason = "compile-time check guarantees lossless u32 -> usize widening"
        )]
        {
            x as usize
        }
    }

    #[inline]
    pub(crate) fn i64_to_f64(x: i64) -> f64 {
        if let Ok(i) = i32::try_from(x) {
            return f64::from(i);
        }
        #[allow(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "exact up to 2^53 tick indices; larger values round for SVG tick generation"
        )]
        {
            x as f64
        }
    }

    #[inline]
    pub(crate) fn f64_to_i64_trunc(x: f64) -> i64 {
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "caller checks/clamps nice_ticks exponent bounds before integer conversion"
        )]
        {
            x as i64
        }
    }

    #[inline]
    pub(crate) fn f64_to_i32_trunc(x: f64) -> i32 {
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "caller converts base-10 exponent from finite f64 magnitude"
        )]
        {
            x as i32
        }
    }

    #[inline]
    pub(crate) fn f64_to_usize_nonneg(x: f64) -> usize {
        let clamped = if x.is_finite() { x.max(0.0) } else { 0.0 };
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "input is non-negative finite value bounded to small index/precision counts"
        )]
        {
            clamped as usize
        }
    }

    #[inline]
    pub(crate) fn f64_to_u8_clamped(x: f64) -> u8 {
        let clamped = if x.is_finite() {
            x.round().clamp(0.0, 255.0)
        } else {
            0.0
        };
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is finite, rounded, and clamped inside [0.0, 255.0]"
        )]
        {
            clamped as u8
        }
    }
}

pub(crate) const SVG_FONT_STACK: &str =
    "Atkinson Hyperlegible Next, Helvetica Neue, Arial, sans-serif";

/// Errors returned by visualization and file export backends.
#[derive(Debug)]
pub enum VizError {
    /// Filesystem or buffered stream I/O failure.
    Io(std::io::Error),
    /// Invalid or non-finite visualization/mesh input data.
    InvalidData(String),
    /// Graphics backend rendering failure.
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
            c if u32::from(c) < 0x20 && c != '\n' && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptKind {
    Normal,
    Sub,
    Super,
}

fn next_rich_segment(s: &str) -> (ScriptKind, &str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if (bytes[i] == b'_' || bytes[i] == b'^')
            && bytes.get(i + 1) == Some(&b'{')
            && let Some(rel_end) = s[i + 2..].find('}')
        {
            if i > 0 {
                return (ScriptKind::Normal, &s[..i], &s[i..]);
            }
            let kind = if bytes[i] == b'_' {
                ScriptKind::Sub
            } else {
                ScriptKind::Super
            };
            let content = &s[i + 2..i + 2 + rel_end];
            let rest = &s[i + 3 + rel_end..];
            return (kind, content, rest);
        }
        i += 1;
        while i < bytes.len() && !s.is_char_boundary(i) {
            i += 1;
        }
    }
    (ScriptKind::Normal, s, "")
}

/// Renders lightweight `_{...}` subscript and `^{...}` superscript markup as XML-escaped SVG `<tspan>` runs.
pub(crate) fn render_svg_rich_text(s: &str, font_size: f64) -> String {
    let sub_fs = (font_size * 0.72).max(8.5);
    let mut out = String::with_capacity(s.len() + 32);
    let mut rest = s;
    while !rest.is_empty() {
        let (kind, seg, next) = next_rich_segment(rest);
        let escaped = escape_xml(seg);
        match kind {
            ScriptKind::Normal => out.push_str(&escaped),
            ScriptKind::Sub => {
                let _ = write!(
                    out,
                    r#"<tspan font-size="{sub_fs:.1}" baseline-shift="sub">{escaped}</tspan>"#
                );
            }
            ScriptKind::Super => {
                let _ = write!(
                    out,
                    r#"<tspan font-size="{sub_fs:.1}" baseline-shift="super">{escaped}</tspan>"#
                );
            }
        }
        rest = next;
    }
    out
}

/// Strips `_{...}` and `^{...}` braces into plain text for bitmap plotters captions.
pub(crate) fn strip_rich_text_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while !rest.is_empty() {
        let (_, seg, next) = next_rich_segment(rest);
        out.push_str(seg);
        rest = next;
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
    let step = nice_num((hi - lo) / cast::usize_to_f64(max_ticks - 1), true);
    let k_start = cast::f64_to_i64_trunc((lo / step - 1.0e-11).ceil());
    let k_end = cast::f64_to_i64_trunc((hi / step + 1.0e-11).floor());
    let mut ticks = Vec::new();
    for k in k_start..=k_end {
        let mut t = cast::i64_to_f64(k) * step;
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

pub(crate) fn estimate_text_width(text: &str, font_size: f64, bold: bool) -> f64 {
    let sub_fs = (font_size * 0.72).max(8.5);
    let mut total = 0.0_f64;
    let mut rest = text;
    while !rest.is_empty() {
        let (kind, seg, next) = next_rich_segment(rest);
        let seg_fs = match kind {
            ScriptKind::Normal => font_size,
            ScriptKind::Sub | ScriptKind::Super => sub_fs,
        };
        let units: f64 =
            seg.chars()
                .map(|ch| match ch {
                    'i' | 'l' | 'I' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' | ' ' | '·' => 0.34,
                    'f' | 'j' | 'r' | 't' | '(' | ')' | '[' | ']' | '-' | '/' | '\\' | '⟨'
                    | '⟩' => 0.44,
                    '0'..='9' => 0.62,
                    'W' | 'M' | 'm' | 'w' | '%' | '@' | '&' | 'Δ' | 'φ' => 0.84,
                    '×' | '−' | '+' | '=' => 0.66,
                    'A'..='Z' | '†' => 0.72,
                    _ => 0.58,
                })
                .sum();
        let weight_factor = if bold { 1.07 } else { 1.02 };
        total += units * seg_fs * weight_factor;
        rest = next;
    }
    total
}

pub(crate) fn fit_font_size(
    text: &str,
    preferred: f64,
    min_size: f64,
    max_width: f64,
    bold: bool,
) -> f64 {
    if text.is_empty() || max_width <= 0.0 {
        return preferred;
    }
    let est = estimate_text_width(text, preferred, bold);
    if est <= max_width {
        preferred
    } else {
        let scaled = preferred * (max_width / est);
        (scaled * 10.0).floor() / 10.0_f64.max(1.0)
    }
    .clamp(min_size, preferred)
}

pub(crate) fn fit_nice_x_ticks(
    lo: f64,
    hi: f64,
    plot_w: f64,
    font_size: f64,
    preferred_max: usize,
) -> (Vec<f64>, Vec<String>) {
    let span = hi - lo;
    for max_t in (3..=preferred_max.max(3)).rev() {
        let (ticks, step) = nice_ticks(lo, hi, max_t);
        let labels: Vec<String> = ticks.iter().map(|&t| format_tick_label(t, step)).collect();
        if ticks.len() <= 2 || span <= 0.0 || !span.is_finite() {
            return (ticks, labels);
        }
        let max_lbl_w = labels
            .iter()
            .map(|l| estimate_text_width(l, font_size, false))
            .fold(0.0_f64, f64::max);
        let min_dx = ticks
            .windows(2)
            .map(|w| plot_w * ((w[1] - w[0]) / span))
            .fold(f64::INFINITY, f64::min);
        if min_dx >= max_lbl_w + 14.0 || max_t == 3 {
            return (ticks, labels);
        }
    }
    let (ticks, step) = nice_ticks(lo, hi, 3);
    let labels = ticks.iter().map(|&t| format_tick_label(t, step)).collect();
    (ticks, labels)
}

fn pow10_small(dec: usize) -> f64 {
    match dec {
        0 => 1.0,
        1 => 10.0,
        2 => 100.0,
        3 => 1_000.0,
        _ => 10_000.0,
    }
}

fn format_sci_compact(v: f64, decimals: usize, trim: bool) -> String {
    let mag = v.abs();
    let mut exp = cast::f64_to_i32_trunc(mag.log10().floor());
    let mut mant = v / 10.0_f64.powi(exp);
    let scale = pow10_small(decimals);
    if (mant.abs() * scale).round() >= 10.0 * scale {
        mant /= 10.0;
        exp += 1;
    }
    let mant_str = format!("{mant:.decimals$}");
    let exp_str = if exp < 0 {
        format!("−{}", exp.unsigned_abs())
    } else {
        format!("{exp}")
    };
    if trim && decimals > 0 {
        let trimmed = mant_str.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}×10^{{{exp_str}}}")
    } else {
        format!("{mant_str}×10^{{{exp_str}}}")
    }
}

fn step_decimals(step: f64) -> usize {
    let s = step.abs();
    if !s.is_finite() || s >= 1.0 - 1.0e-9 {
        return 0;
    }
    for dec in 1..=4 {
        let scaled = s * pow10_small(dec);
        if (scaled - scaled.round()).abs() <= 1.0e-5 * scaled.abs().max(1.0) {
            return dec;
        }
    }
    cast::f64_to_usize_nonneg(-s.log10().floor()).clamp(1, 4)
}

pub(crate) fn format_tick_label(val: f64, step: f64) -> String {
    let tol = 1.0e-12 * step.abs().max(1.0e-30);
    if val.abs() < tol {
        return "0".to_owned();
    }
    let mag = val.abs();
    if !(1.0e-3..1.0e4).contains(&mag) {
        return format_sci_compact(val, 2, true);
    }
    let dec = step_decimals(step);
    let s = format!("{val:.dec$}");
    if s == "-0" || s.starts_with("-0.") && s[3..].chars().all(|c| c == '0') {
        "0".to_owned()
    } else {
        s
    }
}

fn colorbar_decimal_places(vals: &[f64; 5], step: f64) -> usize {
    let all_near_int = vals.iter().all(|&v| (v - v.round()).abs() <= 1.0e-4);
    if step >= 20.0 || (step >= 2.0 && all_near_int) {
        0
    } else if step >= 2.0 {
        1
    } else if step >= 0.2 {
        let tenths = step * 10.0;
        if (tenths - tenths.round()).abs() <= 0.05 {
            1
        } else {
            2
        }
    } else if step >= 0.02 {
        2
    } else {
        3
    }
}

pub(crate) fn format_colorbar_ticks(v_lo: f64, v_hi: f64) -> [String; 5] {
    let span = (v_hi - v_lo).abs();
    let tol = 1.0e-12 * span.max(1.0e-30);
    let vals = [
        v_lo,
        v_lo + 0.25 * (v_hi - v_lo),
        v_lo + 0.5 * (v_hi - v_lo),
        v_lo + 0.75 * (v_hi - v_lo),
        v_hi,
    ];
    let max_mag = v_lo.abs().max(v_hi.abs());
    let use_sci = max_mag > tol && !(1.0e-2..1.0e4).contains(&max_mag);
    let dec = colorbar_decimal_places(&vals, span / 4.0);
    vals.map(|v| {
        if v.abs() < tol {
            "0".to_owned()
        } else if use_sci {
            format_sci_compact(v, 2, false)
        } else {
            let s = format!("{v:.dec$}");
            if s == "-0" || s.starts_with("-0.") && s[3..].chars().all(|c| c == '0') {
                "0".to_owned()
            } else {
                s
            }
        }
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_and_colorbar_formatting_coherence() {
        assert_eq!(format_tick_label(0.0, 0.5), "0");
        assert_eq!(format_tick_label(0.76, 0.005), "0.760");
        assert_eq!(format_tick_label(2.0, 0.5), "2.0");
        assert_eq!(format_tick_label(3.0e15, 1.0e15), "3×10^{15}");
        assert_eq!(format_tick_label(1.25e-4, 1.0e-5), "1.25×10^{−4}");

        // Scientific colorbar stays uniform across full range
        let cb_sci = format_colorbar_ticks(1809.0, 9.54e4);
        assert_eq!(cb_sci[0], "1.81×10^{3}");
        assert_eq!(cb_sci[4], "9.54×10^{4}");

        // Diverging [-0.5, 0.5] keeps exact quarter-steps with clean 0 center
        let cb_div = format_colorbar_ticks(-0.5, 0.5);
        assert_eq!(cb_div, ["-0.50", "-0.25", "0", "0.25", "0.50"]);

        // Wide integer range uses compact integers
        let cb_temp = format_colorbar_ticks(669.0, 901.0);
        assert_eq!(cb_temp, ["669", "727", "785", "843", "901"]);

        // Rich text renderer + plain stripper + width scaling
        let rich = render_svg_rich_text("φ_{0,0}^{†} [n/(cm^{2}·s)]", 18.0);
        assert!(rich.contains(r#"baseline-shift="sub">0,0</tspan>"#));
        assert!(rich.contains(r#"baseline-shift="super">†</tspan>"#));
        assert!(rich.contains(r#"baseline-shift="super">2</tspan>"#));
        assert_eq!(
            strip_rich_text_plain("φ_{0,0}^{†} [n/(cm^{2}·s)]"),
            "φ0,0† [n/(cm2·s)]"
        );
        assert!(
            estimate_text_width("φ_{0,0}", 18.0, false) < estimate_text_width("φ0,0", 18.0, false)
        );

        // Font auto-fit shrinks long strings to fit max width
        let fitted = fit_font_size(
            "3.0 GW_{th} critical TransportSP_{3} eigenmode (Central MOX / Outer Blanket)",
            20.0,
            12.0,
            600.0,
            false,
        );
        assert!((12.0..20.0).contains(&fitted));
        assert!(
            estimate_text_width(
                "3.0 GW_{th} critical TransportSP_{3} eigenmode (Central MOX / Outer Blanket)",
                fitted,
                false
            ) <= 605.0
        );
    }
}
