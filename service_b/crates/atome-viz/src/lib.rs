// SPDX-License-Identifier: MIT

//! Hybrid visualization and telemetry export for Atome:
//! - `vtk`: pure-Rust `.vtu` + `.pvd` series writer for 3D `ParaView` cutaways and MP4 animations.
//! - `charts`: pure-Rust vector SVG line/multi-line charts and `HiDPI` `plotters` PNG outputs.
//! - `heatmap`: pure-Rust vector SVG 2D heatmaps for `RZ` `(r, z)` and hexagonal `(x, y)` cores.
//! - `telemetry`: synchronized 1D scalar `timeseries.csv`, `kinetics.csv`, and `run_meta.csv` outputs.
//!
//! Crate root also owns shared print typography constants, `_{...}`/`^{...}` SVG rich-text
//! parsing, width estimation, nice-tick snapping, and colorbar tick placement.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

// - constants section                                                                - //

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-viz";

pub mod charts;
pub mod error;
pub mod heatmap;
pub mod telemetry;
pub mod vtk;

pub use error::{Result as VizResult, VizError};

/// Audited internal numeric conversions preserving `atome-viz`'s zero internal dependency policy.
pub(crate) mod cast {
    /// Losslessly converts `usize` up to `u32::MAX` to `f64`, rounding larger 64-bit counts.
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

    /// Losslessly widens `u32` to `usize` (enforced at compile time for `>= 32`-bit targets).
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

    /// Converts `i64` tick indices to `f64` (exact up to `2^53`).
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

    /// Truncates a pre-checked `f64` tick index to `i64`.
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

    /// Truncates a finite base-10 exponent from `f64` to `i32`.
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

    /// Clamps non-finite or negative `f64` inputs to `0` before truncating to `usize`.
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

    /// Rounds and clamps a finite `f64` color channel into `[0, 255]` (`0` if non-finite).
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

/// Default sans-serif font stack embedded in generated SVG documents.
pub(crate) const SVG_FONT_STACK: &str =
    "Atkinson Hyperlegible Next, Helvetica Neue, Arial, sans-serif";

// Report-figure typography, in SVG px. The reports print a ~760 px chart canvas at about half the
// 160 mm text width (two panels side by side), so 1 px prints at ~0.29 pt: tick and legend labels
// land near 7 pt, axis titles near 7.8 pt and chart titles near 8.6 pt, next to 8.8 pt captions.
// Every chart and heatmap takes its sizes from here so all figures of all documents match.
/// Chart title size.
pub(crate) const FONT_TITLE: f64 = 30.0;
/// Chart subtitle size.
pub(crate) const FONT_SUBTITLE: f64 = 23.0;
/// Axis and colorbar title size.
pub(crate) const FONT_AXIS_TITLE: f64 = 27.0;
/// Tick label size (axes and colorbars).
pub(crate) const FONT_TICK: f64 = 25.0;
/// Legend label size.
pub(crate) const FONT_LEGEND: f64 = 24.0;
/// Floor for labels shrunk to fit their space (about 6 pt printed).
pub(crate) const FONT_MIN: f64 = 21.0;
/// Gridlines: solid hairlines one shade off white (dashed grids read as thresholds).
pub(crate) const GRID_STROKE: &str = "#e2e8f0";
/// Fill of cells that carry no value (e.g. non-fuel assemblies in a power map).
pub(crate) const NO_DATA_RGB: [u8; 3] = [212, 212, 216];

/// Categorical series colors for print charts. Series take slots in this order unless a chart's
/// meaning fixes a colour (e.g. red for the hottest quantity); either way the sequence a chart
/// shows must pass the report's colour-vision check.
///
/// Validated on a white surface: every slot inside the OKLCH lightness band with chroma >= 0.1
/// and at >= 3:1 contrast (thin lines stay visible in print); adjacent slots separated under
/// protanopia and deuteranopia (worst ΔE 8.6, red–green) and for normal vision; the first three
/// slots (blue, red, green) also pairwise, so any three-series chart may use them in any order.
/// Red is never placed next to amber (normal-vision ΔE 14.4, below the floor of 15).
pub const SERIES_COLORS: [&str; 8] = [
    "#2563eb", // 0 blue
    "#dc2626", // 1 red
    "#059669", // 2 green
    "#9333ea", // 3 purple
    "#d97706", // 4 amber
    "#0891b2", // 5 cyan
    "#db2777", // 6 pink
    "#65a30d", // 7 lime
];

// - functions section                                                                - //

/// Creates missing parent directories for `path` (no-op when `path` has no directory component).
pub(crate) fn ensure_parent_dir(path: &Path) -> Result<(), VizError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Escapes XML markup characters and strips ASCII control chars except `\n` and `\t`.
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

/// Run kind produced by the lightweight `_{...}` / `^{...}` rich-text scanner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptKind {
    Normal,
    Sub,
    Super,
}

/// Splits the leading plain, `_{...}` subscript, or `^{...}` superscript run from `s`.
///
/// Unclosed braces or bare `_`/`^` stay in `ScriptKind::Normal`. Returns `(kind, segment, rest)`.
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
        // Advance past UTF-8 continuation bytes so the next `&s[i..]` slice cannot panic.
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

/// Strips `_{...}` and `^{...}` braces into plain text for bitmap `plotters` captions.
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

/// Snaps `range` to a base-10 multiple in `{1, 2, 5, 10} * 10^k` (Heckbert's nice-number rule).
///
/// `round = true` picks the nearest step for tick spacing; `false` rounds upward for extents.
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

/// Generates round tick positions inside `[lo, hi]` for at most roughly `max_ticks` ticks.
///
/// Returns `(ticks, step)`; snaps near-zero residuals (`|t| < 1e-12 * step`) to exact `0.0`.
/// Guards overflowing spans (e.g. `[-1e308, 1e308]`) so tick iteration is always strictly bounded.
pub(crate) fn nice_ticks(lo: f64, hi: f64, max_ticks: usize) -> (Vec<f64>, f64) {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo || max_ticks < 2 {
        return (vec![lo], 1.0);
    }
    let span = hi - lo;
    if !span.is_finite() {
        return (vec![lo, hi], 1.0);
    }
    let step = nice_num(span / cast::usize_to_f64(max_ticks - 1), true);
    if !step.is_finite() || step <= 0.0 {
        return (vec![lo, hi], 1.0);
    }
    let k_lo_f = (lo / step - 1.0e-11).ceil();
    let k_hi_f = (hi / step + 1.0e-11).floor();
    if !k_lo_f.is_finite() || !k_hi_f.is_finite() || k_hi_f < k_lo_f {
        return (vec![lo, hi], step);
    }
    let k_start = cast::f64_to_i64_trunc(k_lo_f);
    let k_end = cast::f64_to_i64_trunc(k_hi_f);
    let max_cap = i64::try_from(max_ticks.saturating_mul(8).max(64)).unwrap_or(1_024);
    if k_end.saturating_sub(k_start) > max_cap {
        return (vec![lo, hi], step);
    }
    let mut ticks = Vec::new();
    for k in k_start..=k_end {
        let mut t = cast::i64_to_f64(k) * step;
        if t.abs() < 1.0e-12 * step {
            t = 0.0;
        }
        if t >= lo - 1.0e-9 * span && t <= hi + 1.0e-9 * span {
            ticks.push(t.clamp(lo, hi));
        }
    }
    if ticks.is_empty() {
        ticks.push(lo);
        ticks.push(hi);
    }
    (ticks, step)
}

/// Estimates rendered SVG advance width in `px` using per-glyph em factors and `0.72` script scale.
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
        let units: f64 = seg
            .chars()
            .map(|ch| match ch {
                'i' | 'l' | 'I' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' | ' '
                | '·' => 0.34,
                'f' | 'j' | 'r' | 't' | '(' | ')' | '[' | ']' | '-' | '/' | '\\'
                | '⟨' | '⟩' => 0.44,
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

/// Shrinks `preferred` font size (floor `min_size`) so `text` fits inside `max_width` `px`.
///
/// Floors to `0.1` `px` increments so fitted sizes stay conservative under slight font variance.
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
        (scaled * 10.0).floor() / 10.0
    }
    .clamp(min_size, preferred)
}

/// Picks up to `preferred_max` horizontal ticks whose formatted labels keep at least `14` `px` gap.
///
/// Decrements the target count down to `3` until the narrowest adjacent interval clears `max_lbl_w`.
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
        let labels: Vec<String> =
            ticks.iter().map(|&t| format_tick_label(t, step)).collect();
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

/// Fast lookup for `10^dec` with `dec` clamped to `4`.
fn pow10_small(dec: usize) -> f64 {
    match dec {
        0 => 1.0,
        1 => 10.0,
        2 => 100.0,
        3 => 1_000.0,
        _ => 10_000.0,
    }
}

/// Formats `v` as `m×10^{e}` rich text with Unicode minus signs and optional trailing-zero trim.
fn format_sci_compact(v: f64, decimals: usize, trim: bool) -> String {
    let mag = v.abs();
    let mut exp = cast::f64_to_i32_trunc(mag.log10().floor());
    let mut mant = v / 10.0_f64.powi(exp);
    let scale = pow10_small(decimals);
    // Carry into the exponent when rounding pushes e.g. 9.999 to 10.00.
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

/// Infers fractional decimal digits needed to display `step` cleanly (capped at `4`).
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

/// Formats a tick value in fixed notation on `[1e-3, 1e4)` or compact `×10^{e}` otherwise.
///
/// Suppresses `-0` strings and replaces ASCII hyphen-minus with typographic minus (`−`).
pub(crate) fn format_tick_label(val: f64, step: f64) -> String {
    let tol = 1.0e-12 * step.abs().max(1.0e-30);
    if val.abs() < tol {
        return "0".to_owned();
    }
    let mag = val.abs();
    let s = if (1.0e-3..1.0e4).contains(&mag) {
        let dec = step_decimals(step);
        let s = format!("{val:.dec$}");
        if s == "-0" || s.starts_with("-0.") && s[3..].chars().all(|c| c == '0') {
            return "0".to_owned();
        }
        s
    } else {
        format_sci_compact(val, 2, true)
    };
    // Typeset negative values with a true minus sign, as in the document text.
    match s.strip_prefix('-') {
        Some(rest) => format!("−{rest}"),
        None => s,
    }
}

/// Colorbar ticks: round values inside `[v_lo, v_hi]`, each as `(fraction along the bar, label)`.
///
/// Picks 4 to 6 ticks when the range allows it. The ends of the bar are labelled only when they
/// fall on a round value, so every label is a number a reader can quote.
pub(crate) fn colorbar_ticks(v_lo: f64, v_hi: f64) -> Vec<(f64, String)> {
    let span = v_hi - v_lo;
    if !span.is_finite() || span <= 0.0 {
        return vec![(0.5, format_tick_label(v_lo, v_lo.abs().max(1.0)))];
    }
    let mut chosen = nice_ticks(v_lo, v_hi, 5);
    for max_t in [6, 4, 7] {
        if (4..=6).contains(&chosen.0.len()) {
            break;
        }
        let cand = nice_ticks(v_lo, v_hi, max_t);
        if (4..=7).contains(&cand.0.len()) {
            chosen = cand;
        }
    }
    let (ticks, step) = chosen;
    ticks
        .into_iter()
        .map(|t| ((t - v_lo) / span, format_tick_label(t, step)))
        .collect()
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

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

        assert_eq!(format_tick_label(-0.4, 0.2), "−0.4");

        // Colorbar ticks are round values placed at their true position along the bar.
        let labels =
            |v: &[(f64, String)]| v.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>();
        let cb_sci = colorbar_ticks(1809.0, 9.54e4);
        assert_eq!(
            labels(&cb_sci),
            ["2×10^{4}", "4×10^{4}", "6×10^{4}", "8×10^{4}"]
        );
        let cb_div = colorbar_ticks(-0.5, 0.5);
        assert_eq!(labels(&cb_div), ["−0.4", "−0.2", "0", "0.2", "0.4"]);
        assert!((cb_div[2].0 - 0.5).abs() < 1.0e-12);
        let cb_temp = colorbar_ticks(669.0, 901.0);
        assert_eq!(labels(&cb_temp), ["700", "750", "800", "850", "900"]);
        assert!(cb_temp.iter().all(|(f, _)| (0.0..=1.0).contains(f)));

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
            estimate_text_width("φ_{0,0}", 18.0, false)
                < estimate_text_width("φ0,0", 18.0, false)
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

    #[test]
    fn nice_ticks_guards_extreme_and_non_finite_spans() {
        let (ext_ticks, _) = nice_ticks(-1.0e308, 1.0e308, 6);
        assert_eq!(ext_ticks.len(), 2);
        let (nan_ticks, _) = nice_ticks(f64::NAN, 1.0, 6);
        assert_eq!(nan_ticks.len(), 1);
    }

    /// Report-figure floor: on the 760 px canvas printed at half the text width, 19 px is about
    /// 5.5 pt and 13.5 px (sub/superscripts) about 3.9 pt. Long labels shrink, never below these.
    #[test]
    fn report_figures_keep_the_typography_floor() {
        use crate::charts::{LineSeriesSpec, write_multi_line_chart_svg};
        use crate::heatmap::{ColorMap, HeatmapSpec, write_rz_heatmap_svg};

        let dir = unique_temp_dir("typography_floor");
        let pts: Vec<(f64, f64)> = (0..12)
            .map(|i| (cast::usize_to_f64(i), 0.1 * cast::usize_to_f64(i)))
            .collect();
        let chart = dir.join("chart.svg");
        write_multi_line_chart_svg(
            &chart,
            "A deliberately long chart title that must shrink to fit the canvas width somehow",
            "A long horizontal axis title with a unit and a subscript T_{fuel,max} [K]",
            "A long vertical axis title that has to shrink a lot [W/cm^{3}]",
            &[
                LineSeriesSpec {
                    label: "first series with a long legend label",
                    color: SERIES_COLORS[0],
                    points: &pts,
                },
                LineSeriesSpec {
                    label: "second series with a long legend label",
                    color: SERIES_COLORS[1],
                    points: &pts,
                },
                LineSeriesSpec {
                    label: "third",
                    color: SERIES_COLORS[2],
                    points: &pts,
                },
            ],
        )
        .expect("chart");
        let map = dir.join("map.svg");
        let (r, z) = ([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0]);
        write_rz_heatmap_svg(
            &map,
            &r,
            &z,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &HeatmapSpec {
                title: "A deliberately long heatmap title that must shrink to fit the canvas",
                subtitle: "and a long subtitle with sub- and superscripts: ^{239}Pu buildup in W/cm^{3}",
                x_label: "r [cm]",
                y_label: "z [cm]",
                colorbar_label: "Power density P_{fission} [W/cm^{3}]",
                colormap: ColorMap::Inferno,
                show_cell_edges: true,
            },
        )
        .expect("map");
        for path in [&chart, &map] {
            let svg = fs::read_to_string(path).expect("read");
            assert!(
                !svg.contains("stroke-dasharray=\"3,3\""),
                "gridlines are solid"
            );
            let mut rest = svg.as_str();
            while let Some(i) = rest.find("font-size=\"") {
                rest = &rest[i + 11..];
                let end = rest.find('"').expect("closing quote");
                let size: f64 = rest[..end].parse().expect("numeric font size");
                // Sub/superscript tspans carry baseline-shift; everything else is a full label.
                let is_script = rest[end..].starts_with("\" baseline-shift");
                let floor = if is_script { 13.5 } else { FONT_MIN - 2.0 };
                assert!(
                    size >= floor,
                    "{} has font-size {size} < {floor}",
                    path.display()
                );
            }
        }
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
