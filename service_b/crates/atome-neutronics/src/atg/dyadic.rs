// SPDX-License-Identifier: MIT

//! Arithmetic Tensor Geometry (`ATG`) Two-Error `(b, q, eps)` dyadic certifier and
//! Ozaki-style multi-slice signed `INT8` (`w = 7` bits/slice) matrix packer/evaluator.

use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::atg::linalg::rel_l2_err;

// - constants section                                                                - //

/// Signed mantissa bits carried per `INT8` Ozaki slice (`[-127, 127]`, `w = 7`).
pub const OZAKI_SLICE_BITS: u32 = 7;
/// Integer scaling factor fitting signed `i8` (`[-127, 127]`).
pub const OZAKI_SCALE_F64: f64 = 127.0;
/// Exact inverse squared scale factor `1 / (127 * 127)`.
const INV_127_SQ: f64 = 1.0 / (127.0 * 127.0);
/// Minimum guard bits above `b` to eliminate modular carry wraparound `G_q`.
pub const OZAKI_GUARD_BITS_MIN: u32 = 2;
/// Maximum supported Ozaki slice count (`8 * 7 = 56 > 53` FP64 mantissa bits).
pub const OZAKI_MAX_SLICES: usize = 8;

// - structures section                                                               - //

/// Certified Two-Error `(b, q, S)` budget for finite-precision and multi-slice execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoErrorBudget {
    /// Effective dyadic fractional bit width `b = S * w`.
    pub b_frac_bits: u32,
    /// Required modular guard bits `q >= b + OZAKI_GUARD_BITS_MIN` keeping `G_q == 0`.
    pub q_guard_bits: u32,
    /// Number of signed `INT8` slices `S` (`1..=8`).
    pub n_slices: usize,
    /// Bits per slice (`w = 7`).
    pub slice_bits: u32,
    /// Worst-case per-slice integer dot-product bound `k * 127 * 127`.
    pub max_slice_dot_bound_i64: i64,
    /// `true` iff per-slice accumulation fits signed `i32` (`dp4a`) and cross-slice `i64`.
    pub wraparound_free: bool,
    /// Conservative relative truncation error estimate `2^(-(S * w - 1))`.
    pub est_rel_err: f64,
}

/// Ozaki-style multi-slice `INT8` matrix packed 4 signed bytes per little-endian `i32` word
/// (`IDP4A` / `__dp4a` layout `[slice][row][k_word]`).
#[derive(Clone, Debug)]
pub struct PackedOzakiMatrix {
    /// Number of rows `m`.
    pub rows: usize,
    /// Original number of columns `k`.
    pub cols: usize,
    /// Number of packed `i32` words per row (`k.div_ceil(4)`).
    pub k_words: usize,
    /// Number of signed `INT8` slices `S`.
    pub n_slices: usize,
    /// Per-row power-of-two scale exponent `exp_r` (`max_c |mat[r, c]| <= 2^exp_r`).
    pub row_exps: Vec<i32>,
    /// Packed `i32` buffer of length `n_slices * rows * k_words`.
    pub packed_s8x4: Vec<i32>,
}

/// Certifier planning `b, q, S` for Two-Error decomposition `Y = Z_b + G_q + L`.
pub struct AtgDyadicCertifier;

impl AtgDyadicCertifier {
    // functions
    /// Plans the minimum Ozaki slice count `S` achieving `est_rel_err <= target_rel_err` (`C43`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid tolerance or overflow.
    pub fn plan(
        target_rel_err: f64,
        k_inner: usize,
    ) -> Result<TwoErrorBudget, NeutronicsError> {
        let chosen = atome_kernel::atg_dyadic::ozaki_plan_slices_f64(target_rel_err)
            .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))?;
        Self::certify_slices(chosen, k_inner)
    }

    /// Certifies wraparound-freedom and error bound for a fixed slice count `n_slices` (`C43`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `n_slices` is outside `1..=8`.
    pub fn certify_slices(
        n_slices: usize,
        k_inner: usize,
    ) -> Result<TwoErrorBudget, NeutronicsError> {
        let b_eff = atome_kernel::atg_dyadic::ozaki_effective_bits(n_slices).ok_or_else(
            || {
                NeutronicsError::InvalidInput(format!(
                    "n_slices must be in 1..={OZAKI_MAX_SLICES}, got {n_slices}"
                ))
            },
        )?;
        let q_guard_bits = atome_kernel::atg_dyadic::ozaki_guard_bits(n_slices)
            .ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "n_slices must be in 1..={OZAKI_MAX_SLICES}, got {n_slices}"
                ))
            })?;
        let (max_slice_dot_bound_i64, wraparound_free) =
            atome_kernel::atg_dyadic::ozaki_slice_dot_bound(n_slices, k_inner)
                .ok_or_else(|| {
                    NeutronicsError::InvalidInput(format!(
                        "n_slices must be in 1..={OZAKI_MAX_SLICES}, got {n_slices}"
                    ))
                })?;
        let b_frac_bits = b_eff + 1;
        let est_rel_err = (-f64::from(b_eff)).exp2();
        Ok(TwoErrorBudget {
            b_frac_bits,
            q_guard_bits,
            n_slices,
            slice_bits: OZAKI_SLICE_BITS,
            max_slice_dot_bound_i64,
            wraparound_free,
            est_rel_err,
        })
    }
}

impl PackedOzakiMatrix {
    // constructors
    /// Slices a row-major `rows x cols` FP64 matrix into `n_slices` signed `INT8` planes
    /// packed 4 bytes per little-endian `i32` word (matching CUDA `__dp4a`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid dimensions or `n_slices`.
    pub fn from_row_major_f64(
        mat: &[f64],
        rows: usize,
        cols: usize,
        n_slices: usize,
    ) -> Result<Self, NeutronicsError> {
        if rows == 0 || cols == 0 {
            return Err(NeutronicsError::InvalidInput(
                "PackedOzakiMatrix requires rows >= 1 and cols >= 1".to_owned(),
            ));
        }
        if !(1..=OZAKI_MAX_SLICES).contains(&n_slices) {
            return Err(NeutronicsError::InvalidInput(format!(
                "n_slices must be in 1..={OZAKI_MAX_SLICES}, got {n_slices}"
            )));
        }
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            NeutronicsError::InvalidInput("PackedOzakiMatrix shape overflow".to_owned())
        })?;
        if mat.len() != expected {
            return Err(NeutronicsError::InvalidInput(format!(
                "PackedOzakiMatrix len {} != expected {expected}",
                mat.len()
            )));
        }
        let k_words =
            atome_kernel::atg_dyadic::ozaki_packed_k_words(cols).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "PackedOzakiMatrix k_words overflow".to_owned(),
                )
            })?;
        let packed_len =
            atome_kernel::atg_dyadic::ozaki_packed_buf_len(n_slices, rows, cols)
                .ok_or_else(|| {
                    NeutronicsError::InvalidInput(
                        "PackedOzakiMatrix packed buffer overflow".to_owned(),
                    )
                })?;
        let mut row_exps = vec![0_i32; rows];
        let mut packed_s8x4 = vec![0_i32; packed_len];
        let mut rem = vec![0.0_f64; cols];
        let step_mul = usize_to_f64(1_usize << OZAKI_SLICE_BITS);

        for r in 0..rows {
            let src_row = &mat[r * cols..(r + 1) * cols];
            let max_abs = src_row.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let exp_r = if max_abs > 0.0 && max_abs.is_finite() {
                let raw = max_abs.log2().ceil();
                f64_to_i32_clamped(raw)
            } else {
                0
            };
            row_exps[r] = exp_r;
            let inv_scale = (-f64::from(exp_r)).exp2();
            for (dst, &v) in rem.iter_mut().zip(src_row) {
                *dst = if v.is_finite() { v * inv_scale } else { 0.0 };
            }
            for s in 0..n_slices {
                let base = (s * rows + r) * k_words;
                for w in 0..k_words {
                    let mut word = 0_u32;
                    for lane in 0..4 {
                        let c = w * 4 + lane;
                        if c >= cols {
                            break;
                        }
                        let q = (rem[c] * OZAKI_SCALE_F64).round().clamp(-127.0, 127.0);
                        rem[c] = (rem[c] - q / OZAKI_SCALE_F64) * step_mul;
                        let qi = f64_to_i8_clamped(q);
                        let byte = u32::from(qi.to_ne_bytes()[0]);
                        word |= byte << (lane * 8);
                    }
                    packed_s8x4[base + w] = i32::from_ne_bytes(word.to_ne_bytes());
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            k_words,
            n_slices,
            row_exps,
            packed_s8x4,
        })
    }
}

// - functions section                                                                - //

/// Exact CPU mirror of `dev_dp4a_packed` in `atg_int8_kernels.cu`.
#[inline]
#[must_use]
pub fn dp4a_packed_ref(pa: i32, pb: i32, acc: i32) -> i32 {
    let ab = pa.to_le_bytes();
    let bb = pb.to_le_bytes();
    let mut sum = acc;
    for lane in 0..4 {
        let ai = i32::from(i8::from_ne_bytes([ab[lane]]));
        let bi = i32::from(i8::from_ne_bytes([bb[lane]]));
        sum = sum.wrapping_add(ai * bi);
    }
    sum
}

/// Computes `C = A * B^T` using triangular Ozaki slice pruning (`sa + sb < n_slices`) and
/// exact `i64` cross-slice diagonal accumulation matching `atg_ozaki_gemm_batched_s8_f64`
/// bit for bit. Returns `(c_row_major, max_abs_i64_acc)`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on shape or slice mismatch.
pub fn ozaki_gemm_packed_cpu_ref(
    a: &PackedOzakiMatrix,
    b_t: &PackedOzakiMatrix,
    n_slices: usize,
) -> Result<(Vec<f64>, i64), NeutronicsError> {
    if a.cols != b_t.cols || a.k_words != b_t.k_words {
        return Err(NeutronicsError::InvalidInput(format!(
            "Ozaki GEMM inner mismatch: A.cols={} vs B.cols={}",
            a.cols, b_t.cols
        )));
    }
    if n_slices == 0 || n_slices > a.n_slices || n_slices > b_t.n_slices {
        return Err(NeutronicsError::InvalidInput(format!(
            "n_slices={n_slices} out of packed bounds (A={}, B={})",
            a.n_slices, b_t.n_slices
        )));
    }
    let m = a.rows;
    let n = b_t.rows;
    let kw = a.k_words;
    let mut c_out = vec![0.0_f64; m * n];
    let mut max_acc = 0_i64;
    let w_i32 = i32::try_from(OZAKI_SLICE_BITS).unwrap_or(7);

    for r in 0..m {
        let ea = a.row_exps[r];
        for c in 0..n {
            let eb = b_t.row_exps[c];
            let mut sum = 0.0_f64;
            for diag in (0..n_slices).rev() {
                let mut diag_acc = 0_i64;
                for sa in 0..=diag {
                    let sb = diag - sa;
                    let a_off = (sa * m + r) * kw;
                    let b_off = (sb * n + c) * kw;
                    let mut dot = 0_i32;
                    for w in 0..kw {
                        dot = dp4a_packed_ref(
                            a.packed_s8x4[a_off + w],
                            b_t.packed_s8x4[b_off + w],
                            dot,
                        );
                    }
                    diag_acc += i64::from(dot);
                }
                max_acc = max_acc.max(diag_acc.abs());
                let shift = ea + eb - w_i32 * i32::try_from(diag).unwrap_or(0);
                let scale = INV_127_SQ * f64::from(shift).exp2();
                sum += i64_to_f64_exact_high(diag_acc) * scale;
            }
            c_out[r * n + c] = sum;
        }
    }
    Ok((c_out, max_acc))
}

/// Block-exponent dyadic lattice quantization onto `2^(-b_bits) * Z`.
/// Returns `(quantized, rel_l2_error)`.
#[must_use]
pub fn quantize_dyadic(vals: &[f64], b_bits: u32) -> (Vec<f64>, f64) {
    let max_abs = vals.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return (vals.to_vec(), 0.0);
    }
    let exp = max_abs.log2().floor();
    let step = (exp - f64::from(b_bits)).exp2();
    let out: Vec<f64> = vals.iter().map(|&v| (v / step).round() * step).collect();
    let err = rel_l2_err(vals, &out);
    (out, err)
}

/// Converts a finite rounded `f64` inside `[-127, 127]` to signed `i8` without `as`.
fn f64_to_i8_clamped(v: f64) -> i8 {
    let clamped = v.round().clamp(-127.0, 127.0);
    let mut acc = 0_i8;
    let mut rem = clamped;
    if rem < 0.0 {
        let mut mag = 0_i8;
        let mut r = -rem;
        for bit in (0..7).rev() {
            let step = f64::from(1_i16 << bit);
            if r >= step {
                mag |= 1_i8 << bit;
                r -= step;
            }
        }
        acc = -mag;
    } else {
        for bit in (0..7).rev() {
            let step = f64::from(1_i16 << bit);
            if rem >= step {
                acc |= 1_i8 << bit;
                rem -= step;
            }
        }
    }
    acc
}

/// Converts a finite `f64` exponent into `i32` clamped to `[-1000, 1000]` without `as`.
fn f64_to_i32_clamped(v: f64) -> i32 {
    let c = v.clamp(-1000.0, 1000.0);
    let neg = c < 0.0;
    let mut rem = c.abs();
    let mut mag = 0_i32;
    for bit in (0..11).rev() {
        let step = f64::from(1_i32 << bit);
        if rem >= step {
            mag |= 1_i32 << bit;
            rem -= step;
        }
    }
    if neg { -mag } else { mag }
}

/// Converts `i64` to `f64` without `as` casts (exact for `|v| < 2^53`).
fn i64_to_f64_exact_high(v: i64) -> f64 {
    const TWO32: f64 = 4_294_967_296.0;
    let neg = v < 0;
    let mag = v.unsigned_abs();
    let hi = u32::try_from(mag >> 32).unwrap_or(0);
    let lo = u32::try_from(mag & 0xFFFF_FFFF).unwrap_or(0);
    let out = f64::from(hi) * TWO32 + f64::from(lo);
    if neg { -out } else { out }
}
