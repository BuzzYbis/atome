// SPDX-License-Identifier: MIT

//! Chebyshev Rational Approximation Method (CRAM-14 / CRAM-16) in Incomplete Partial
//! Fraction (`IPF`) and Partial Fraction Decomposition (`PFD`) forms (`ATOME-SPEC-02` Alg. 4).
//!
//! - CRAM-14 PFD (`THETA14_PFD`, `ALPHA14_PFD`, `CRAM14_ALPHA0`) follows Pusa (2012,
//!   `arXiv:1206.2880` Table 1); `THETA14_IPF` / `ALPHA14_IPF` are algebraically factored from
//!   that PFD representation (`max|r_IPF - r_PFD| < 1e-15`).
//! - CRAM-16 (`THETA16`, `ALPHA16_IPF`, `CRAM16_ALPHA0`) follows Isotalo & Pusa (2016,
//!   *Nucl. Sci. Eng.* 183) / `OpenMC`; the paired `ALPHA16_PFD` residues reach `~3.5e-15` error at
//!   `z = 0` vs `~3.8e-16` for IPF-16.
//!
//! Pipeline: canonicalize CSR (`C9` sorted rows, explicit diagonal) -> compute or reuse
//! `SymbolicOrdering` -> factorize `(h * A - theta_k * I)` across all `K / 2` upper-half-plane
//! poles -> execute `M_sub` substeps reusing cached LU factors -> clamp minor negative round-off.

use crate::DepletionError;
use atome_data::CsrMatrixF64;
use atome_kernel::bateman::{
    ClampSummary, clamp_nuclide_densities_f64, validate_bateman_csr,
};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::cram_ctrl::{cram_half_order, cram_substep_f64, cram_total_solves};
use atome_kernel::csr::csr_row_range;
use rayon::prelude::*;
use std::borrow::Cow;

use crate::c64::C64;
use crate::sparse_lu::{SparseComplexLu, SymbolicOrdering};

// - constants section                                                                - //

// ---- CRAM-14 constants (Pusa 2012, arXiv:1206.2880 Table 1) ----

/// CRAM-14 asymptotic constant `alpha_0` (Pusa 2012).
pub const CRAM14_ALPHA0: f64 = 1.832_174_378_254_041_3e-14;

/// Upper-half-plane complex poles `theta_k` for CRAM-14 `PFD` (Pusa 2012).
#[allow(
    clippy::excessive_precision,
    reason = "published CRAM-14 PFD pole literals from Pusa (2012) preserved at full mantissa width"
)]
const THETA14_PFD: [C64; 7] = [
    C64::new(-8.897_773_186_468_889e0, 1.663_098_261_990_208_5e1),
    C64::new(-3.703_275_049_423_448e0, 1.365_637_187_148_326_8e1),
    C64::new(-2.087_586_382_501_301_3e-1, 1.099_126_056_190_126e1),
    C64::new(3.993_369_710_578_568_5e0, 6.004_831_642_235_037e0),
    C64::new(5.089_345_060_580_624_5e0, 3.588_824_029_027_006_5e0),
    C64::new(5.623_142_572_745_977e0, 1.194_069_046_343_967e0),
    C64::new(2.269_783_829_231_112_7e0, 8.461_737_973_040_221e0),
];

/// Complex residues `alpha_k` for CRAM-14 `PFD` (Pusa 2012).
#[allow(
    clippy::excessive_precision,
    reason = "published CRAM-14 PFD residue literals from Pusa (2012) preserved at full mantissa width"
)]
const ALPHA14_PFD: [C64; 7] = [
    C64::new(-7.154_288_063_589_067e-5, 1.436_104_334_954_13e-4),
    C64::new(9.439_025_310_736_169e-3, -1.718_479_195_848_301_8e-2),
    C64::new(-3.763_600_387_822_697e-1, 3.351_834_702_945_010_4e-1),
    C64::new(-2.349_823_209_108_27e1, -5.808_359_129_714_207e0),
    C64::new(4.693_327_448_883_129e1, 4.564_364_976_882_776e1),
    C64::new(-2.787_516_194_014_564_6e1, -1.021_473_399_905_645_1e2),
    C64::new(4.807_112_098_832_509e0, -1.320_979_383_742_872_4e0),
];

/// Ordered upper-half-plane complex poles `theta_k` for CRAM-14 `IPF`.
#[allow(
    clippy::excessive_precision,
    reason = "CRAM-14 IPF factored pole literals derived from Pusa (2012)"
)]
const THETA14_IPF: [C64; 7] = [
    C64::new(2.269_783_829_231_112_7e0, 8.461_737_973_040_221e0),
    C64::new(5.089_345_060_580_624_5e0, 3.588_824_029_027_006_5e0),
    C64::new(-3.703_275_049_423_448e0, 1.365_637_187_148_326_8e1),
    C64::new(5.623_142_572_745_977e0, 1.194_069_046_343_967e0),
    C64::new(3.993_369_710_578_568_5e0, 6.004_831_642_235_037e0),
    C64::new(-2.087_586_382_501_301_3e-1, 1.099_126_056_190_126e1),
    C64::new(-8.897_773_186_468_889e0, 1.663_098_261_990_208_5e1),
];

/// Factored complex residues `alpha_k` for CRAM-14 `IPF`.
#[allow(
    clippy::excessive_precision,
    reason = "CRAM-14 IPF factored residue literals derived from Pusa (2012)"
)]
const ALPHA14_IPF: [C64; 7] = [
    C64::new(3.715_320_866_117_134_7e3, -2.276_535_139_872_217_3e4),
    C64::new(1.174_374_207_327_438_6e2, -1.639_111_880_044_573_2e3),
    C64::new(1.665_303_607_774_130_8e2, -3.760_569_318_936_778_4e2),
    C64::new(4.673_445_020_780_966e2, -3.596_957_130_147_228e4),
    C64::new(3.244_550_110_171_383_6e1, -8.893_391_185_002_673e1),
    C64::new(2.393_672_894_210_777_8e1, -2.844_525_930_967_321_2e1),
    C64::new(2.266_928_452_454_66e1, -7.243_643_325_924_763e0),
];

// ---- CRAM-16 constants (Isotalo & Pusa 2016 / OpenMC) ----

/// CRAM-16 asymptotic constant `alpha_0` (Isotalo & Pusa 2016).
pub const CRAM16_ALPHA0: f64 = 2.124_853_710_495_224e-16;

/// Upper-half-plane complex poles `theta_k` for CRAM-16 (`IPF` and `PFD`).
const THETA16: [C64; 8] = [
    C64::new(3.509_103_608_414_918e0, 8.436_198_985_884_374e0),
    C64::new(5.948_152_268_951_177e0, 3.587_457_362_018_322e0),
    C64::new(-5.264_971_343_442_647e0, 1.622_022_147_316_793e1),
    C64::new(1.419_375_897_185_666e0, 1.092_536_348_449_672e1),
    C64::new(6.416_177_699_099_435e0, 1.194_122_393_370_139e0),
    C64::new(4.993_174_737_717_997e0, 5.996_881_713_603_942e0),
    C64::new(-1.413_928_462_488_886e0, 1.349_772_569_889_275e1),
    C64::new(-1.084_391_707_869_699e1, 1.927_744_616_718_165e1),
];

/// Factored complex residues `alpha_k` for CRAM-16 `IPF`.
const ALPHA16_IPF: [C64; 8] = [
    C64::new(5.464_930_576_870_21e3, -3.797_983_575_308_356e4),
    C64::new(9.045_112_476_907_548e1, -1.115_537_522_430_261e3),
    C64::new(2.344_818_070_467_641e2, -4.228_020_157_070_496e2),
    C64::new(9.453_304_067_358_312e1, -2.951_294_291_446_048e2),
    C64::new(7.283_792_954_673_409e2, -1.205_646_080_220_011e5),
    C64::new(3.648_229_059_594_851e1, -1.155_509_621_409_682e2),
    C64::new(2.547_321_630_156_819e1, -2.639_500_283_021_502e1),
    C64::new(2.394_538_338_734_709e1, -5.650_522_971_778_156e0),
];

/// Complex residues `alpha_k` for CRAM-16 `PFD`.
#[allow(
    clippy::excessive_precision,
    reason = "published CRAM-16 PFD residue literals from Isotalo & Pusa (2016)"
)]
const ALPHA16_PFD: [C64; 8] = [
    C64::new(1.505_958_527_002_347_9e1, -5.751_405_277_642_194e0),
    C64::new(1.133_977_517_848_394_6e2, 1.019_472_170_421_586_1e2),
    C64::new(2.115_174_218_246_563e-4, 4.389_296_964_738_065e-3),
    C64::new(-1.479_300_711_355_801_5e0, 1.768_658_832_378_294_7e0),
    C64::new(-6.450_087_802_553_976e1, -2.245_944_076_265_21e2),
    C64::new(-6.251_839_246_320_796e1, -1.119_039_109_428_324_4e1),
    C64::new(4.102_313_683_541_043e-2, -1.574_346_617_345_540_8e-1),
    C64::new(-5.090_152_186_523_1e-7, -2.422_001_765_285_229e-5),
];

// - enumerations section                                                             - //

/// Supported CRAM rational approximation orders (`K in {14, 16}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CramOrder {
    /// Order-14 CRAM (`K = 14`, 7 conjugate pole pairs).
    Cram14,
    /// Order-16 CRAM (`K = 16`, 8 conjugate pole pairs).
    Cram16,
}

impl CramOrder {
    // functions
    /// Returns the polynomial/rational degree (`14` or `16`).
    #[must_use]
    pub const fn order_u32(self) -> u32 {
        match self {
            Self::Cram14 => 14,
            Self::Cram16 => 16,
        }
    }

    /// Returns the half-order `K / 2` (`7` or `8`).
    #[must_use]
    pub fn half_order(self) -> usize {
        let fallback = match self {
            Self::Cram14 => 7,
            Self::Cram16 => 8,
        };
        cram_half_order(self.order_u32()).unwrap_or(fallback)
    }
}

/// Numerical evaluation form for CRAM rational factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CramForm {
    /// Incomplete Partial Fraction product form (default, prevents large residue cancellation).
    Ipf,
    /// Additive Partial Fraction Decomposition form.
    Pfd,
}

// - structures section                                                               - //

/// Configuration for [`CramFactorizedStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CramConfig {
    /// Rational approximation order (`Cram14` or `Cram16`).
    pub order: CramOrder,
    /// Factor evaluation form (`Ipf` or `Pfd`).
    pub form: CramForm,
    /// Integer substep count `M_sub >= 1` (`h = dt_s / M_sub`) reusing cached complex LU factors.
    pub m_sub: usize,
    /// Clamp minor negative round-off (`N_k <- max(0, N_k)`) and record [`ClampSummary`].
    pub clamp_negative: bool,
}

impl Default for CramConfig {
    fn default() -> Self {
        Self {
            order: CramOrder::Cram16,
            form: CramForm::Ipf,
            m_sub: 1,
            clamp_negative: true,
        }
    }
}

/// Diagnostics produced by a CRAM matrix-exponential application.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CramStepResult {
    /// Negative density clamping diagnostics (`ClampSummary`).
    pub clamp: ClampSummary,
    /// Total sparse complex triangular solves executed across substeps and poles.
    pub total_solves: usize,
    /// Substep interval length `dt_s / M_sub` in seconds.
    pub substep_dt_s: f64,
    /// `true` when time-varying integration fell back to clamped midpoint quadrature.
    pub used_metzler_fallback: bool,
}

// - functions section                                                                - //

/// Returns `(alpha_0, thetas, alphas)` for `(order, form)`; conjugate lower-half-plane poles
/// are folded into `2 * Re(alpha_k * x_k)` during application.
fn cram_constants(
    order: CramOrder,
    form: CramForm,
) -> (f64, &'static [C64], &'static [C64]) {
    match (order, form) {
        (CramOrder::Cram14, CramForm::Ipf) => (CRAM14_ALPHA0, &THETA14_IPF, &ALPHA14_IPF),
        (CramOrder::Cram14, CramForm::Pfd) => (CRAM14_ALPHA0, &THETA14_PFD, &ALPHA14_PFD),
        (CramOrder::Cram16, CramForm::Ipf) => (CRAM16_ALPHA0, &THETA16, &ALPHA16_IPF),
        (CramOrder::Cram16, CramForm::Pfd) => (CRAM16_ALPHA0, &THETA16, &ALPHA16_PFD),
    }
}

/// Borrowing canonicalizer avoiding a deep CSR clone when `csr` is already `C9`-canonical.
pub(crate) fn canonicalize_bateman_csr_cow(
    csr: &CsrMatrixF64,
) -> Result<Cow<'_, CsrMatrixF64>, DepletionError> {
    csr.validate("Bateman matrix")?;
    let n = u32_to_usize(csr.n_rows);
    if n >= u32_to_usize(u32::MAX) || u32_to_usize(csr.n_cols) != n {
        return Err(DepletionError::InvalidInput(
            "Bateman matrix must be square with n < u32::MAX".to_string(),
        ));
    }
    if validate_bateman_csr(n, &csr.indptr, &csr.indices) {
        return Ok(Cow::Borrowed(csr));
    }
    Ok(Cow::Owned(canonicalize_bateman_csr(csr)?))
}

/// Promotes any square `CsrMatrixF64` into canonical Bateman CSR (strictly ascending columns
/// per row and explicit `(r, r)` diagonal slot in every row), validated by `C9` [`validate_bateman_csr`].
///
/// # Errors
/// Returns [`DepletionError`] if `csr` fails validation, is non-square, or exceeds `u32` bounds.
pub fn canonicalize_bateman_csr(
    csr: &CsrMatrixF64,
) -> Result<CsrMatrixF64, DepletionError> {
    csr.validate("Bateman matrix")?;
    let n = u32_to_usize(csr.n_rows);
    if n >= u32_to_usize(u32::MAX) || u32_to_usize(csr.n_cols) != n {
        return Err(DepletionError::InvalidInput(
            "Bateman matrix must be square with n < u32::MAX".to_string(),
        ));
    }
    if validate_bateman_csr(n, &csr.indptr, &csr.indices) {
        return Ok(csr.clone());
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(csr.indices.len() + n);
    let mut values = Vec::with_capacity(csr.values.len() + n);
    let mut row_entries: Vec<(u32, f64)> = Vec::new();

    for r in 0..n {
        let row_start = indices.len();
        indptr.push(usize_to_u32(row_start)?);
        row_entries.clear();
        let (start, end) = csr_row_range(&csr.indptr, r);
        for k in start..end {
            row_entries.push((csr.indices[k], csr.values[k]));
        }
        // Inject a zero diagonal entry before sort/dedup to guarantee an explicit `(r, r)` slot
        // (`C9` invariant) without altering any existing diagonal value.
        row_entries.push((usize_to_u32(r)?, 0.0));
        row_entries.sort_unstable_by_key(|&(col, _)| col);

        for (col, val) in row_entries.drain(..) {
            if let Some(&last_col) = indices.last()
                && indices.len() > row_start
                && last_col == col
            {
                let last_idx = values.len() - 1;
                values[last_idx] += val;
            } else {
                indices.push(col);
                values.push(val);
            }
        }
    }
    indptr.push(usize_to_u32(indices.len())?);

    let out = CsrMatrixF64 {
        n_rows: csr.n_rows,
        n_cols: csr.n_cols,
        indptr,
        indices,
        values,
    };
    if !validate_bateman_csr(n, &out.indptr, &out.indices) {
        return Err(DepletionError::InvalidInput(
            "canonicalize_bateman_csr failed C9 Bateman CSR invariant".to_string(),
        ));
    }
    Ok(out)
}

/// Cached complex LU factorizations `(A * h - theta_k * I)` across all `K/2` conjugate pole pairs,
/// reusable across `M_sub` internal CRAM substeps (`ATOME-SPEC-02` Algorithm 4).
#[derive(Clone, Debug)]
pub struct CramFactorizedStep {
    n: usize,
    config: CramConfig,
    h_s: f64,
    total_solves: usize,
    alpha0: f64,
    alphas: &'static [C64],
    poles_lu: Vec<SparseComplexLu>,
}

impl CramFactorizedStep {
    /// Computes (or reuses) `SymbolicOrdering` and factorizes `(h * A - theta_k * I)` for all `K/2` poles.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `a_csr`, `dt_s`, or `config.m_sub` are invalid, or complex LU fails.
    pub fn factorize(
        a_csr: &CsrMatrixF64,
        dt_s: f64,
        config: CramConfig,
        cached_ordering: Option<&SymbolicOrdering>,
    ) -> Result<(Self, SymbolicOrdering), DepletionError> {
        let canonical = canonicalize_bateman_csr_cow(a_csr)?;
        let n = u32_to_usize(canonical.n_rows);
        let half = config.order.half_order();
        let total_solves = cram_total_solves(half, config.m_sub).ok_or_else(|| {
            DepletionError::InvalidInput(format!(
                "invalid CRAM substep count m_sub={} (must be >= 1 without overflow)",
                config.m_sub
            ))
        })?;
        let h_s = cram_substep_f64(dt_s, config.m_sub)?;

        let ordering = match cached_ordering {
            Some(ord) if ord.is_valid_for(n) => ord.clone(),
            _ => SymbolicOrdering::compute_min_degree(
                n,
                &canonical.indptr,
                &canonical.indices,
            )?,
        };

        let (alpha0, thetas, alphas) = cram_constants(config.order, config.form);
        if !atome_kernel::cram_lu::cram_pole_count_matches_order(
            config.order.order_u32(),
            thetas.len(),
        ) || alphas.len() != thetas.len()
        {
            return Err(DepletionError::InvalidInput(format!(
                "CRAM pole/residue count ({}, {}) disagrees with order {}",
                thetas.len(),
                alphas.len(),
                config.order.order_u32()
            )));
        }

        let mut poles_lu: Vec<SparseComplexLu> = Vec::with_capacity(half);
        // Pole 0 establishes the Gilbert-Peierls symbolic pattern; remaining poles share the same
        // sparsity graph and attempt guarded numeric-only refactorization via that template.
        for &theta_k in thetas {
            let lu = match poles_lu.first() {
                None => SparseComplexLu::factorize_shifted(
                    &canonical, h_s, theta_k, &ordering,
                )?,
                Some(tpl) => SparseComplexLu::factorize_shifted_with_template(
                    &canonical, h_s, theta_k, &ordering, tpl,
                )?,
            };
            poles_lu.push(lu);
        }

        Ok((
            Self {
                n,
                config,
                h_s,
                total_solves,
                alpha0,
                alphas,
                poles_lu,
            },
            ordering,
        ))
    }

    /// Substep interval length `dt_s / M_sub` in seconds.
    #[must_use]
    pub fn substep_dt_s(&self) -> f64 {
        self.h_s
    }

    /// Total LU fill nonzeros summed over all `K / 2` complex conjugate poles.
    #[must_use]
    pub fn total_lu_nnz(&self) -> usize {
        self.poles_lu.iter().map(SparseComplexLu::nnz_lu).sum()
    }

    /// Applies `exp(A * dt_s) * n_state` in place across all `M_sub` CRAM substeps reusing cached LUs.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `n_state` length mismatches, contains non-finite values, or clamping fails.
    pub fn apply(&self, n_state: &mut [f64]) -> Result<CramStepResult, DepletionError> {
        if n_state.len() != self.n {
            return Err(DepletionError::InvalidInput(format!(
                "CRAM state vector length {} != matrix dimension {}",
                n_state.len(),
                self.n
            )));
        }
        if n_state.iter().any(|v| !v.is_finite()) {
            return Err(DepletionError::InvalidInput(
                "CRAM input nuclide vector contains non-finite value".to_string(),
            ));
        }

        if self.n == 0 {
            let clamp = clamp_nuclide_densities_f64(n_state)?;
            return Ok(CramStepResult {
                clamp,
                total_solves: self.total_solves,
                substep_dt_s: self.h_s,
                used_metzler_fallback: false,
            });
        }

        let n = self.n;
        let mut w = vec![C64::ZERO; n];
        let mut y = vec![C64::ZERO; n];
        let mut sol = vec![C64::ZERO; n];
        let mut executed_solves = 0_usize;

        match self.config.form {
            // IPF product form updates `n_state` sequentially:
            //   n <- alpha_0 * prod_k (I + 2 * Re(alpha_k * (h * A - theta_k * I)^{-1})) * n.
            CramForm::Ipf => {
                for _sub in 0..self.config.m_sub {
                    for (lu_k, &alpha_k) in self.poles_lu.iter().zip(self.alphas.iter()) {
                        lu_k.solve_real_rhs_with_work(n_state, &mut sol, &mut w, &mut y);
                        executed_solves += 1;
                        for i in 0..n {
                            n_state[i] += 2.0 * (alpha_k * sol[i]).re;
                        }
                    }
                    for v in n_state.iter_mut() {
                        *v *= self.alpha0;
                    }
                }
            }
            // PFD additive form evaluates all poles against the fixed substep input `n_state`:
            //   n_next = alpha_0 * n_state + 2 * sum_k Re(alpha_k * (h * A - theta_k * I)^{-1} * n_state).
            CramForm::Pfd => {
                let mut accum = vec![0.0_f64; n];
                for _sub in 0..self.config.m_sub {
                    for (acc, &v) in accum.iter_mut().zip(n_state.iter()) {
                        *acc = self.alpha0 * v;
                    }
                    for (lu_k, &alpha_k) in self.poles_lu.iter().zip(self.alphas.iter()) {
                        lu_k.solve_real_rhs_with_work(n_state, &mut sol, &mut w, &mut y);
                        executed_solves += 1;
                        for i in 0..n {
                            accum[i] += 2.0 * (alpha_k * sol[i]).re;
                        }
                    }
                    n_state.copy_from_slice(&accum);
                }
            }
        }
        debug_assert_eq!(executed_solves, self.total_solves);

        let clamp = if self.config.clamp_negative {
            clamp_nuclide_densities_f64(n_state)?
        } else {
            // Measure clamping diagnostics on a copy so `n_state` remains unmodified.
            let mut copy = n_state.to_vec();
            clamp_nuclide_densities_f64(&mut copy)?
        };

        Ok(CramStepResult {
            clamp,
            total_solves: self.total_solves,
            substep_dt_s: self.h_s,
            used_metzler_fallback: false,
        })
    }
}

/// Evaluates `exp(a_csr * dt_s) * n_init` reusing an optional `cached_ordering`.
///
/// # Errors
/// Returns [`DepletionError`] if factorization or CRAM application fails.
pub fn cram_expm_vec_with_ordering(
    a_csr: &CsrMatrixF64,
    dt_s: f64,
    n_init: &[f64],
    config: CramConfig,
    cached_ordering: Option<&SymbolicOrdering>,
) -> Result<(Vec<f64>, CramStepResult), DepletionError> {
    let (step, _) = CramFactorizedStep::factorize(a_csr, dt_s, config, cached_ordering)?;
    let mut out = n_init.to_vec();
    let stats = step.apply(&mut out)?;
    Ok((out, stats))
}

/// Evaluates `exp(a_csr * dt_s) * n_init` with `CramConfig` in a single call.
///
/// # Errors
/// Returns [`DepletionError`] if factorization or CRAM application fails.
pub fn cram_expm_vec(
    a_csr: &CsrMatrixF64,
    dt_s: f64,
    n_init: &[f64],
    config: CramConfig,
) -> Result<(Vec<f64>, CramStepResult), DepletionError> {
    cram_expm_vec_with_ordering(a_csr, dt_s, n_init, config, None)
}

/// Evaluates `exp(A_z * dt_s) * n_z` in parallel across independent burnup zones via `rayon`,
/// sharing a precomputed `SymbolicOrdering` when supplied.
///
/// # Errors
/// Returns [`DepletionError`] if zone slices mismatch or any zone fails factorization/application.
pub fn deplete_zones_parallel(
    zone_matrices: &[CsrMatrixF64],
    zone_n_init: &[Vec<f64>],
    dt_s: f64,
    config: CramConfig,
    shared_ordering: Option<&SymbolicOrdering>,
) -> Result<Vec<(Vec<f64>, CramStepResult)>, DepletionError> {
    if zone_matrices.len() != zone_n_init.len() {
        return Err(DepletionError::InvalidInput(
            "deplete_zones_parallel: matrix/state slice lengths differ".to_string(),
        ));
    }
    if zone_matrices.is_empty() {
        return Ok(Vec::new());
    }
    let ord_owned;
    let ord_ref = if let Some(o) = shared_ordering {
        Some(o)
    } else {
        let canonical0 = canonicalize_bateman_csr_cow(&zone_matrices[0])?;
        ord_owned = SymbolicOrdering::compute_min_degree(
            u32_to_usize(canonical0.n_rows),
            &canonical0.indptr,
            &canonical0.indices,
        )?;
        Some(&ord_owned)
    };

    zone_matrices
        .par_iter()
        .zip(zone_n_init.par_iter())
        .map(|(a_csr, n_init)| {
            let (step, _) = CramFactorizedStep::factorize(a_csr, dt_s, config, ord_ref)?;
            let mut out = n_init.clone();
            let stats = step.apply(&mut out)?;
            Ok((out, stats))
        })
        .collect()
}
