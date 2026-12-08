//! Pure, zero-IO flat FP64 SoA/CSR domain structs and `NuclearDataBundle` v1.0 validation.
//!
//! Designed for O(1) device upload to large-GPU simulation backends without pointer-chasing
//! or IO dependencies.

pub use atome_kernel::units::*;

use atome_kernel::bsr::{find_bsr_entry, validate_bsr_symmetric_with_diag};
use atome_kernel::csr::{csr_row_range, validate_csr};
use atome_kernel::interp::{find_bracket_u64, is_strictly_ascending_u64};
use atome_kernel::transpose::{csr_transpose_u32_map, transpose_block2x2_f64};
use atome_kernel::zai::is_valid_bundle_zai;

/// Exact SI Joules per electronvolt (2019 SI redefinition).
pub const EV_TO_JOULE: f64 = 1.602_176_634e-19;

/// Converts a finite `f64` into a strictly order-preserving `u64` total-order key.
#[inline]
pub fn f64_order_key(v: f64) -> u64 {
    let normalized = if v == 0.0 { 0.0 } else { v };
    let bits = normalized.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

/// Encodes a finite strictly ascending `f64` axis into `u64` order keys verified by `atome-kernel`.
pub fn encode_strictly_ascending_f64_keys(axis: &[f64], name: &str) -> Result<Vec<u64>, SolverErr> {
    if axis.len() < 2 {
        return Err(SolverErr::InvalidInput(format!(
            "axis `{name}` must have at least 2 points (got {})",
            axis.len()
        )));
    }
    let mut keys = Vec::with_capacity(axis.len());
    for &v in axis {
        if !v.is_finite() {
            return Err(SolverErr::InvalidInput(format!(
                "axis `{name}` contains non-finite value"
            )));
        }
        keys.push(f64_order_key(v));
    }
    if !is_strictly_ascending_u64(&keys) {
        return Err(SolverErr::InvalidInput(format!(
            "axis `{name}` is not strictly ascending"
        )));
    }
    Ok(keys)
}

/// Binary-searches a pre-validated strictly ascending `f64`/`u64`-key axis using Creusot-proved
/// `atome_kernel::interp::find_bracket_u64`.
pub fn find_bracket_f64(axis: &[f64], keys: &[u64], x: f64) -> Result<(usize, usize), SolverErr> {
    if !x.is_finite() {
        return Err(SolverErr::InvalidInput(
            "interpolation query value is non-finite".to_string(),
        ));
    }
    if axis.len() < 2 || axis.len() != keys.len() || !is_strictly_ascending_u64(keys) {
        return Err(SolverErr::InvalidInput(
            "invalid interpolation axis/key invariant".to_string(),
        ));
    }
    Ok(find_bracket_u64(keys, f64_order_key(x)))
}

/// Flat GPU-ready CSR matrix (`row = dst g`, `col = src g'`) with `u32` indices and `f64` values.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrixF64 {
    pub n_rows: u32,
    pub n_cols: u32,
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub values: Vec<f64>,
}

impl CsrMatrixF64 {
    pub fn validate(&self, label: &str) -> Result<(), SolverErr> {
        let nr = self.n_rows as usize;
        let nc = self.n_cols as usize;
        if nr == usize::MAX {
            return Err(SolverErr::InvalidInput(format!("{label}: n_rows overflow")));
        }
        if !validate_csr(nr, nc, &self.indptr, &self.indices) {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: invalid CSR indptr/indices structure"
            )));
        }
        if self.values.len() != self.indices.len() {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: CSR values length ({}) != indices length ({})",
                self.values.len(),
                self.indices.len()
            )));
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: CSR contains non-finite value"
            )));
        }
        Ok(())
    }

    /// Outgoing column sum `sum_{g' != g} sigma_{l, g -> g'}` for source group `src_g = g`.
    /// Note CSR rows store `dst g'` and columns store `src g`.
    pub fn off_diag_column_sum(&self, src_g: usize) -> f64 {
        let mut sum = 0.0;
        let nr = self.n_rows as usize;
        for dst in 0..nr {
            if dst == src_g {
                continue;
            }
            let (start, end) = csr_row_range(&self.indptr, dst);
            for k in start..end {
                if self.indices[k] as usize == src_g {
                    sum += self.values[k];
                }
            }
        }
        sum
    }

    /// Diagonal entry `sigma_{l, g -> g}` (returns 0.0 if absent).
    pub fn diag_entry(&self, g: usize) -> f64 {
        if g >= self.n_rows as usize {
            return 0.0;
        }
        let (start, end) = csr_row_range(&self.indptr, g);
        for k in start..end {
            if self.indices[k] as usize == g {
                return self.values[k];
            }
        }
        0.0
    }

    /// Computes `y = A * x` for an `n_rows x n_cols` CSR matrix.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nr = self.n_rows as usize;
        assert_eq!(x.len(), self.n_cols as usize);
        assert_eq!(y.len(), nr);
        for (r, y_r) in y.iter_mut().enumerate().take(nr) {
            let (start, end) = csr_row_range(&self.indptr, r);
            let mut acc = 0.0;
            for k in start..end {
                acc += self.values[k] * x[self.indices[k] as usize];
            }
            *y_r = acc;
        }
    }

    /// Maximum entrywise asymmetry `max_{i,j} |A_{ij} - A_{ji}|`.
    pub fn max_asymmetry(&self) -> f64 {
        let nr = self.n_rows as usize;
        let mut max_diff = 0.0_f64;
        for r in 0..nr {
            let (start, end) = csr_row_range(&self.indptr, r);
            for k in start..end {
                let c = self.indices[k] as usize;
                let v_rc = self.values[k];
                let (c_start, c_end) = csr_row_range(&self.indptr, c);
                let mut v_cr = 0.0;
                for k2 in c_start..c_end {
                    if self.indices[k2] as usize == r {
                        v_cr = self.values[k2];
                        break;
                    }
                }
                max_diff = max_diff.max((v_rc - v_cr).abs());
            }
        }
        max_diff
    }

    /// Computes the exact algebraic CSR transpose `A^T` using Creusot-verified `C7` [`csr_transpose_u32_map`].
    pub fn transpose(&self) -> Result<Self, SolverErr> {
        self.validate("CsrMatrixF64::transpose source")?;
        let nr = self.n_rows as usize;
        let nc = self.n_cols as usize;
        let (t_indptr, t_indices, perm) =
            csr_transpose_u32_map(nr, nc, &self.indptr, &self.indices)?;
        let values: Vec<f64> = perm.into_iter().map(|k| self.values[k]).collect();
        let out = Self {
            n_rows: self.n_cols,
            n_cols: self.n_rows,
            indptr: t_indptr,
            indices: t_indices,
            values,
        };
        out.validate("CsrMatrixF64::transpose result")?;
        Ok(out)
    }
}

/// Pure VTK unstructured geometry data produced by `GeometryEngine` for `atome-viz`.
#[derive(Clone, Debug, PartialEq)]
pub struct VtkGeometryData {
    pub points: Vec<[f64; 3]>,
    pub connectivity: Vec<u32>,
    pub offsets: Vec<u32>,
    pub cell_types: Vec<u8>,
}

/// GPU-ready flat symmetric 2x2 block-sparse-row matrix (`SP3` within-group operator).
#[derive(Clone, Debug, PartialEq)]
pub struct Bsr2x2MatrixF64 {
    pub n_cells: u32,
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    /// Flat row-major 2x2 blocks `[b00, b01, b10, b11]` per nonzero entry.
    pub blocks: Vec<[f64; 4]>,
}

impl Bsr2x2MatrixF64 {
    pub fn validate(&self, label: &str) -> Result<(), SolverErr> {
        let nc = self.n_cells as usize;
        if nc >= u32::MAX as usize {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: n_cells overflow"
            )));
        }
        if !validate_bsr_symmetric_with_diag(nc, &self.indptr, &self.indices) {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: invalid or asymmetric BSR sparsity pattern"
            )));
        }
        if self.blocks.len() != self.indices.len() {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: BSR blocks length ({}) != indices length ({})",
                self.blocks.len(),
                self.indices.len()
            )));
        }
        if self.blocks.iter().any(|b| b.iter().any(|v| !v.is_finite())) {
            return Err(SolverErr::InvalidInput(format!(
                "{label}: BSR contains non-finite block entry"
            )));
        }
        Ok(())
    }

    /// Computes `y = A * x` on flat 2-component unknowns `[phi0_hat_0, phi2_0, ...]`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells as usize;
        assert_eq!(x.len(), 2 * nc);
        assert_eq!(y.len(), 2 * nc);
        for r in 0..nc {
            let (start, end) = csr_row_range(&self.indptr, r);
            let mut acc0 = 0.0;
            let mut acc1 = 0.0;
            for k in start..end {
                let c = self.indices[k] as usize;
                let b = self.blocks[k];
                let x0 = x[2 * c];
                let x1 = x[2 * c + 1];
                acc0 += b[0] * x0 + b[1] * x1;
                acc1 += b[2] * x0 + b[3] * x1;
            }
            y[2 * r] = acc0;
            y[2 * r + 1] = acc1;
        }
    }

    /// Returns the 2x2 diagonal block `[b00, b01, b10, b11]` for cell `row`.
    pub fn diag_block(&self, row: usize) -> [f64; 4] {
        let k = find_bsr_entry(&self.indptr, &self.indices, row, row as u32)
            .expect("validated BSR has diagonal entry");
        self.blocks[k]
    }

    /// Maximum entrywise block-transpose asymmetry `max |A_{ij} - A_{ji}^T|`.
    pub fn max_asymmetry(&self) -> f64 {
        let nc = self.n_cells as usize;
        let mut max_diff = 0.0_f64;
        for r in 0..nc {
            let (start, end) = csr_row_range(&self.indptr, r);
            for k in start..end {
                let c = self.indices[k] as usize;
                let a = self.blocks[k];
                let Some(k2) = find_bsr_entry(&self.indptr, &self.indices, c, r as u32) else {
                    return f64::INFINITY;
                };
                let b = self.blocks[k2];
                max_diff = max_diff
                    .max((a[0] - b[0]).abs())
                    .max((a[1] - b[2]).abs())
                    .max((a[2] - b[1]).abs())
                    .max((a[3] - b[3]).abs());
            }
        }
        max_diff
    }

    /// Computes the exact algebraic 2x2-block transpose `A^T` using Creusot-verified `C7`
    /// [`csr_transpose_u32_map`] and [`transpose_block2x2_f64`].
    pub fn transpose(&self) -> Result<Self, SolverErr> {
        self.validate("Bsr2x2MatrixF64::transpose source")?;
        let nc = self.n_cells as usize;
        let (t_indptr, t_indices, perm) =
            csr_transpose_u32_map(nc, nc, &self.indptr, &self.indices)?;
        let blocks: Vec<[f64; 4]> = perm
            .into_iter()
            .map(|k| transpose_block2x2_f64(self.blocks[k]))
            .collect();
        let out = Self {
            n_cells: self.n_cells,
            indptr: t_indptr,
            indices: t_indices,
            blocks,
        };
        out.validate("Bsr2x2MatrixF64::transpose result")?;
        Ok(out)
    }
}

/// Lightweight manifest metadata parsed from `manifest.json` plus normalized interpolation axes.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub schema_version: String,
    pub library_id: String,
    pub sha256_provenance: String,
    pub bundle_sha256: String,
    pub njoy_version: String,
    pub openmc_version: String,
    pub hdf5_version: String,
    pub energy_bounds_ev: Vec<f64>,
    pub num_groups: usize,
    pub delayed_group_count: usize,
    pub delayed_lambda_s_inv: Vec<f64>,
    pub legendre_order_max: usize,
    pub allow_upscatter: bool,
    pub temperature_grid_k: Vec<f64>,
    pub sqrt_t_grid: Vec<f64>,
    pub sqrt_t_keys: Vec<u64>,
    pub sigma0_grid_b_raw: Vec<f64>,
    pub sigma0_grid_b_asc: Vec<f64>,
    pub ln_sigma0_grid_asc: Vec<f64>,
    pub ln_sigma0_keys: Vec<u64>,
    pub sigma0_was_reversed: bool,
    pub region_ids: Vec<String>,
    pub rx_names: Vec<String>,
    pub rx_ss_names: Vec<String>,
    pub nuclide_zais: Vec<u32>,
}

impl Manifest {
    pub fn rx_index(&self, name: &str) -> Option<usize> {
        self.rx_names.iter().position(|r| r == name)
    }

    pub fn rx_ss_index(&self, name: &str) -> Option<usize> {
        self.rx_ss_names.iter().position(|r| r == name)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecayBranching {
    pub mode_id: Vec<u8>,
    pub target_zais: Vec<u32>,
    pub branching_ratios: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransmutationBranching {
    pub rx_id: Vec<u8>,
    pub target_zais: Vec<u32>,
    pub isomeric_ratios: Vec<f64>, // flat [K_t * G]
}

#[derive(Clone, Debug, PartialEq)]
pub struct FissionYields {
    pub incident_energies_ev: Vec<f64>,
    pub product_zais: Vec<u32>,
    pub indep_yields: Vec<f64>, // flat [N_E * K_y]
    pub cum_yields: Vec<f64>,   // flat [N_E * K_y]
    pub sf_product_zais: Vec<u32>,
    pub sf_yields: Vec<f64>,
}

/// Per-nuclide nuclear data stored in flat contiguous arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclideData {
    pub zai: u32,
    pub atomic_mass_amu: f64,
    pub decay_lambda_s_inv: f64,
    pub lambda_sf_s_inv: f64,
    pub kappa_prompt_j: f64,
    pub kappa_decay_j: f64,
    pub kappa_capture_j: f64,
    pub sigma_inf: Vec<f64>,          // flat [N_rx * G]
    pub f_factors: Vec<f64>,          // flat [N_rx_ss * N_T * N_s0_asc * G]
    pub scatter_l: Vec<CsrMatrixF64>, // len = legendre_order_max + 1
    pub chi_prompt: Vec<f64>,         // [G]
    pub chi_delayed: Vec<f64>,        // flat [I * G]
    pub nu_prompt: Vec<f64>,          // [G]
    pub nu_delayed: Vec<f64>,         // flat [I * G]
    pub decay_branching: DecayBranching,
    pub transmutation_branching: TransmutationBranching,
    pub fission_yields: FissionYields,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EscapeXsMetadata {
    pub bell_factor: f64,
    pub mean_chord_cm: Vec<f64>,  // [N_reg]
    pub dancoff: Vec<f64>,        // flat [N_reg * G]
    pub sigma_e_cm_inv: Vec<f64>, // flat [N_reg * G]
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecayHeatMetadata {
    pub alpha_h: Vec<f64>,        // [J]
    pub lambda_h_s_inv: Vec<f64>, // [J]
}

/// Immutable, validated in-memory `NuclearDataBundle` v1.0.
///
/// All fields are private and can only be constructed via [`NuclearDataBundle::try_new`],
/// guaranteeing at the type level that all structural, physics, and Creusot-verified axis
/// invariants hold for the lifetime of the value.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclearDataBundle {
    manifest: Manifest,
    inv_velocity_s_per_cm: Vec<f64>, // flat [N_reg * G]
    escape_xs: EscapeXsMetadata,
    decay_heat: DecayHeatMetadata,
    /// Optional flat `[N_reg * G]` Superhomogenization (SPH) equivalence factors.
    sph_factors: Option<Vec<f64>>,
    nuclides: Vec<NuclideData>,
}

impl NuclearDataBundle {
    /// Constructs a `NuclearDataBundle` after running full [`NuclearDataBundle::validate`].
    pub fn try_new(
        manifest: Manifest,
        inv_velocity_s_per_cm: Vec<f64>,
        escape_xs: EscapeXsMetadata,
        decay_heat: DecayHeatMetadata,
        sph_factors: Option<Vec<f64>>,
        nuclides: Vec<NuclideData>,
    ) -> Result<Self, SolverErr> {
        let bundle = Self {
            manifest,
            inv_velocity_s_per_cm,
            escape_xs,
            decay_heat,
            sph_factors,
            nuclides,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn inv_velocity_s_per_cm(&self) -> &[f64] {
        &self.inv_velocity_s_per_cm
    }

    pub fn escape_xs(&self) -> &EscapeXsMetadata {
        &self.escape_xs
    }

    pub fn decay_heat(&self) -> &DecayHeatMetadata {
        &self.decay_heat
    }

    pub fn sph_factors(&self) -> Option<&[f64]> {
        self.sph_factors.as_deref()
    }

    pub fn nuclides(&self) -> &[NuclideData] {
        &self.nuclides
    }

    /// O(log N_T) bracket search in `sqrt(T)` using the pre-validated `sqrt_t_keys` invariant.
    pub fn bracket_sqrt_t(&self, sqrt_t: f64) -> Result<(usize, usize), SolverErr> {
        if !sqrt_t.is_finite() {
            return Err(SolverErr::InvalidInput(
                "interpolation query sqrt(T) is non-finite".to_string(),
            ));
        }
        Ok(find_bracket_u64(
            &self.manifest.sqrt_t_keys,
            f64_order_key(sqrt_t),
        ))
    }

    /// O(log N_s0) bracket search in `ln(sigma0)` using the pre-validated `ln_sigma0_keys` invariant.
    pub fn bracket_ln_sigma0(&self, ln_sigma0: f64) -> Result<(usize, usize), SolverErr> {
        if !ln_sigma0.is_finite() {
            return Err(SolverErr::InvalidInput(
                "interpolation query ln(sigma0) is non-finite".to_string(),
            ));
        }
        Ok(find_bracket_u64(
            &self.manifest.ln_sigma0_keys,
            f64_order_key(ln_sigma0),
        ))
    }

    pub fn nuclide_by_zai(&self, zai: u32) -> Option<&NuclideData> {
        self.nuclides.iter().find(|n| n.zai == zai)
    }

    pub fn region_sph(&self, region_idx: usize) -> Option<&[f64]> {
        let g = self.manifest.num_groups;
        self.sph_factors.as_ref().and_then(|s| {
            let start = region_idx * g;
            let end = start + g;
            s.get(start..end)
        })
    }

    pub fn validate(&self) -> Result<(), SolverErr> {
        let m = &self.manifest;
        if m.schema_version != "1.0.0" {
            return Err(SolverErr::InvalidInput(format!(
                "unsupported schema_version '{}'",
                m.schema_version
            )));
        }
        let g = m.num_groups;
        if g == 0 {
            return Err(SolverErr::InvalidInput(
                "num_groups must be >= 1".to_string(),
            ));
        }
        if m.energy_bounds_ev.len() != g + 1 {
            return Err(SolverErr::InvalidInput(format!(
                "energy_bounds_ev length ({}) != num_groups + 1 ({})",
                m.energy_bounds_ev.len(),
                g + 1
            )));
        }
        for i in 0..g {
            if !m.energy_bounds_ev[i].is_finite()
                || !m.energy_bounds_ev[i + 1].is_finite()
                || m.energy_bounds_ev[i] <= m.energy_bounds_ev[i + 1]
            {
                return Err(SolverErr::InvalidInput(format!(
                    "energy_bounds_ev not strictly decreasing at index {i}"
                )));
            }
        }
        if m.energy_bounds_ev[g] <= 0.0 || !m.energy_bounds_ev[0].is_finite() {
            return Err(SolverErr::InvalidInput(
                "energy_bounds_ev must be finite and strictly positive".to_string(),
            ));
        }

        let n_reg = m.region_ids.len();
        if n_reg == 0 {
            return Err(SolverErr::InvalidInput(
                "region_ids cannot be empty".to_string(),
            ));
        }
        {
            let mut seen_regs = std::collections::HashSet::with_capacity(n_reg);
            for reg_id in &m.region_ids {
                if reg_id.is_empty()
                    || reg_id.contains('/')
                    || reg_id.contains('\\')
                    || reg_id.contains('\0')
                    || reg_id == "."
                    || reg_id.contains("..")
                {
                    return Err(SolverErr::InvalidInput(format!(
                        "unsafe region_id '{reg_id}'"
                    )));
                }
                if !seen_regs.insert(reg_id.as_str()) {
                    return Err(SolverErr::InvalidInput(format!(
                        "duplicate region_id '{reg_id}'"
                    )));
                }
            }
        }
        if self.inv_velocity_s_per_cm.len() != n_reg * g
            || self
                .inv_velocity_s_per_cm
                .iter()
                .any(|&v| v <= 0.0 || !v.is_finite())
        {
            return Err(SolverErr::InvalidInput(
                "invalid /metadata/inv_velocity_s_per_cm".to_string(),
            ));
        }
        if !self.escape_xs.bell_factor.is_finite()
            || self.escape_xs.bell_factor <= 0.0
            || self.escape_xs.mean_chord_cm.len() != n_reg
            || self
                .escape_xs
                .mean_chord_cm
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
            || self.escape_xs.dancoff.len() != n_reg * g
            || self
                .escape_xs
                .dancoff
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            || self.escape_xs.sigma_e_cm_inv.len() != n_reg * g
            || self
                .escape_xs
                .sigma_e_cm_inv
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(SolverErr::InvalidInput(
                "invalid /metadata/escape_xs shapes or bounds".to_string(),
            ));
        }
        let alpha_sum: f64 = self.decay_heat.alpha_h.iter().sum();
        if self.decay_heat.alpha_h.is_empty()
            || self.decay_heat.alpha_h.len() != self.decay_heat.lambda_h_s_inv.len()
            || self
                .decay_heat
                .alpha_h
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
            || self
                .decay_heat
                .lambda_h_s_inv
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
            || !alpha_sum.is_finite()
            || (alpha_sum - 1.0).abs() > 1e-5
        {
            return Err(SolverErr::InvalidInput(
                "invalid /metadata/decay_heat_ans51".to_string(),
            ));
        }
        if let Some(ref sph) = self.sph_factors
            && (sph.len() != n_reg * g || sph.iter().any(|&v| !v.is_finite() || v <= 0.0))
        {
            return Err(SolverErr::InvalidInput(
                "invalid /macro_tables/*/sph_factors (length != N_reg*G or non-positive)"
                    .to_string(),
            ));
        }

        if m.sqrt_t_grid.len() < 2
            || m.sqrt_t_keys.len() != m.sqrt_t_grid.len()
            || !is_strictly_ascending_u64(&m.sqrt_t_keys)
            || m.sqrt_t_grid
                .iter()
                .zip(&m.sqrt_t_keys)
                .any(|(&v, &k)| k != f64_order_key(v))
        {
            return Err(SolverErr::InvalidInput(
                "invalid sqrt(T) grid/keys".to_string(),
            ));
        }
        if m.ln_sigma0_grid_asc.len() < 2
            || m.ln_sigma0_keys.len() != m.ln_sigma0_grid_asc.len()
            || !is_strictly_ascending_u64(&m.ln_sigma0_keys)
            || m.ln_sigma0_grid_asc
                .iter()
                .zip(&m.ln_sigma0_keys)
                .any(|(&v, &k)| k != f64_order_key(v))
        {
            return Err(SolverErr::InvalidInput(
                "invalid ln(sigma0) grid/keys".to_string(),
            ));
        }

        let n_rx = m.rx_names.len();
        let n_rx_ss = m.rx_ss_names.len();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();
        let i_del = m.delayed_group_count;
        if m.delayed_lambda_s_inv.len() != i_del
            || m.delayed_lambda_s_inv
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(SolverErr::InvalidInput(
                "delayed_lambda_s_inv length or domain mismatch".to_string(),
            ));
        }
        if self.nuclides.is_empty() {
            return Err(SolverErr::InvalidInput(
                "nuclides cannot be empty".to_string(),
            ));
        }
        if self.nuclides.len() != m.nuclide_zais.len() {
            return Err(SolverErr::InvalidInput(
                "nuclide count mismatch".to_string(),
            ));
        }

        let idx_t = m
            .rx_index("total")
            .ok_or_else(|| SolverErr::InvalidInput("rx_names missing 'total'".to_string()))?;
        let idx_a = m
            .rx_index("absorption")
            .ok_or_else(|| SolverErr::InvalidInput("rx_names missing 'absorption'".to_string()))?;
        let idx_f = m
            .rx_index("fission")
            .ok_or_else(|| SolverErr::InvalidInput("rx_names missing 'fission'".to_string()))?;
        let idx_n2n = m
            .rx_index("n2n")
            .ok_or_else(|| SolverErr::InvalidInput("rx_names missing 'n2n'".to_string()))?;
        let idx_n3n = m.rx_index("n3n");

        let mut seen_zais = std::collections::HashSet::with_capacity(self.nuclides.len());
        for (nuc_i, nuc) in self.nuclides.iter().enumerate() {
            if !is_valid_bundle_zai(nuc.zai) || nuc.zai != m.nuclide_zais[nuc_i] {
                return Err(SolverErr::InvalidInput(format!(
                    "invalid or mismatched nuclide ZAI {}",
                    nuc.zai
                )));
            }
            if !seen_zais.insert(nuc.zai) {
                return Err(SolverErr::InvalidInput(format!(
                    "duplicate nuclide ZAI {}",
                    nuc.zai
                )));
            }
            if !nuc.atomic_mass_amu.is_finite()
                || nuc.atomic_mass_amu <= 0.0
                || !nuc.decay_lambda_s_inv.is_finite()
                || nuc.decay_lambda_s_inv < 0.0
                || !nuc.lambda_sf_s_inv.is_finite()
                || nuc.lambda_sf_s_inv < 0.0
                || !nuc.kappa_prompt_j.is_finite()
                || nuc.kappa_prompt_j < 0.0
                || !nuc.kappa_decay_j.is_finite()
                || nuc.kappa_decay_j < 0.0
                || !nuc.kappa_capture_j.is_finite()
                || nuc.kappa_capture_j < 0.0
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} invalid scalar metadata",
                    nuc.zai
                )));
            }
            if nuc.sigma_inf.len() != n_rx * g {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} sigma_inf shape mismatch",
                    nuc.zai
                )));
            }
            if nuc.sigma_inf.iter().any(|&v| v < 0.0 || !v.is_finite()) {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} negative or non-finite sigma_inf",
                    nuc.zai
                )));
            }
            if nuc.f_factors.len() != n_rx_ss * n_t * n_s0 * g {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} f_factors shape mismatch",
                    nuc.zai
                )));
            }
            if nuc.f_factors.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} non-positive f_factor",
                    nuc.zai
                )));
            }
            if nuc.scatter_l.len() != m.legendre_order_max + 1 {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} scatter_l order count mismatch",
                    nuc.zai
                )));
            }
            for (l, mat) in nuc.scatter_l.iter().enumerate() {
                if mat.n_rows as usize != g || mat.n_cols as usize != g {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} scatter_l{l} dimensions != {g}x{g}",
                        nuc.zai
                    )));
                }
                mat.validate(&format!("nuclide {} scatter_l{l}", nuc.zai))?;
            }

            // Fission spectrum normalization check (only when fissile: sum(nu_prompt + sum nu_delayed) > 0)
            let is_fissile = nuc.nu_prompt.iter().any(|&v| v > 0.0)
                || (0..g).any(|grp| nuc.sigma_inf[idx_f * g + grp] > 0.0);
            if nuc.chi_prompt.len() != g
                || nuc.chi_delayed.len() != i_del * g
                || nuc.nu_prompt.len() != g
                || nuc.nu_delayed.len() != i_del * g
                || nuc.chi_prompt.iter().any(|&v| !v.is_finite() || v < 0.0)
                || nuc.chi_delayed.iter().any(|&v| !v.is_finite() || v < 0.0)
                || nuc.nu_prompt.iter().any(|&v| !v.is_finite() || v < 0.0)
                || nuc.nu_delayed.iter().any(|&v| !v.is_finite() || v < 0.0)
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} fission_spectra shape or domain mismatch",
                    nuc.zai
                )));
            }
            if is_fissile {
                let chi_p_sum: f64 = nuc.chi_prompt.iter().sum();
                if (chi_p_sum - 1.0).abs() > 1e-10 {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} chi_prompt sum {chi_p_sum} != 1",
                        nuc.zai
                    )));
                }
                for d in 0..i_del {
                    let chi_d_sum: f64 = nuc.chi_delayed[d * g..(d + 1) * g].iter().sum();
                    if (chi_d_sum - 1.0).abs() > 1e-10 {
                        return Err(SolverErr::InvalidInput(format!(
                            "nuclide {} chi_delayed[{d}] sum {chi_d_sum} != 1",
                            nuc.zai
                        )));
                    }
                }
            }

            // Decay branching shapes, valid target ZAIs, and sum = 1 when unstable
            let kd = nuc.decay_branching.mode_id.len();
            if nuc.decay_branching.target_zais.len() != kd
                || nuc.decay_branching.branching_ratios.len() != kd
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} decay_branching array length mismatch",
                    nuc.zai
                )));
            }
            for &mode_id in &nuc.decay_branching.mode_id {
                if mode_id > 7 {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} decay mode_id {mode_id} outside 0..=7",
                        nuc.zai
                    )));
                }
            }
            for &tz in &nuc.decay_branching.target_zais {
                if !is_valid_bundle_zai(tz) {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} invalid decay target ZAI {tz}",
                        nuc.zai
                    )));
                }
            }
            for &b in &nuc.decay_branching.branching_ratios {
                if b < 0.0 || !b.is_finite() {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} invalid decay branching ratio",
                        nuc.zai
                    )));
                }
            }
            if nuc.decay_lambda_s_inv > 0.0 && kd > 0 {
                let total_br: f64 = nuc.decay_branching.branching_ratios.iter().sum();
                if (total_br - 1.0).abs() > 1e-10 {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} decay branching sum {total_br} != 1",
                        nuc.zai
                    )));
                }
            }

            // Transmutation branching shapes, supported rx_id values, and valid target ZAIs
            let kt = nuc.transmutation_branching.rx_id.len();
            if nuc.transmutation_branching.target_zais.len() != kt
                || nuc.transmutation_branching.isomeric_ratios.len() != kt * g
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} transmutation_branching shape mismatch",
                    nuc.zai
                )));
            }
            for &rx_id in &nuc.transmutation_branching.rx_id {
                if rx_id > 5 {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} unsupported transmutation rx_id {rx_id} (expected 0..=5)",
                        nuc.zai
                    )));
                }
                if rx_id == 4
                    && m.rx_index("nn_prime")
                        .or_else(|| m.rx_index("inelastic"))
                        .is_none()
                {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} transmutation rx_id 4 requires 'nn_prime' or 'inelastic' in rx_names",
                        nuc.zai
                    )));
                }
                if rx_id == 5 && m.rx_index("n3n").is_none() {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} transmutation rx_id 5 requires 'n3n' in rx_names",
                        nuc.zai
                    )));
                }
            }
            for &tz in &nuc.transmutation_branching.target_zais {
                if !is_valid_bundle_zai(tz) {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} invalid transmutation target ZAI {tz}",
                        nuc.zai
                    )));
                }
            }
            if nuc
                .transmutation_branching
                .isomeric_ratios
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} invalid isomeric ratio outside [0, 1]",
                    nuc.zai
                )));
            }

            // Fission yields (neutron-induced [N_E * K_y] and spontaneous fission [K_sf])
            let ne = nuc.fission_yields.incident_energies_ev.len();
            let ky = nuc.fission_yields.product_zais.len();
            if (ne == 0) != (ky == 0)
                || nuc.fission_yields.indep_yields.len() != ne * ky
                || nuc.fission_yields.cum_yields.len() != ne * ky
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} fission_yields shape mismatch",
                    nuc.zai
                )));
            }
            if nuc
                .fission_yields
                .incident_energies_ev
                .windows(2)
                .any(|w| w[0] >= w[1])
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} fission_yields incident_energies_ev not strictly ascending",
                    nuc.zai
                )));
            }
            if nuc
                .fission_yields
                .incident_energies_ev
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
                || nuc
                    .fission_yields
                    .indep_yields
                    .iter()
                    .any(|&v| !v.is_finite() || v < 0.0)
                || nuc
                    .fission_yields
                    .cum_yields
                    .iter()
                    .any(|&v| !v.is_finite() || v < 0.0)
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} negative or non-finite fission yields",
                    nuc.zai
                )));
            }
            for &pz in &nuc.fission_yields.product_zais {
                if !is_valid_bundle_zai(pz) {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} invalid fission product ZAI {pz}",
                        nuc.zai
                    )));
                }
            }
            let ksf = nuc.fission_yields.sf_product_zais.len();
            if nuc.fission_yields.sf_yields.len() != ksf
                || nuc
                    .fission_yields
                    .sf_yields
                    .iter()
                    .any(|&v| !v.is_finite() || v < 0.0)
            {
                return Err(SolverErr::InvalidInput(format!(
                    "nuclide {} sf_yields shape or domain mismatch",
                    nuc.zai
                )));
            }
            for &pz in &nuc.fission_yields.sf_product_zais {
                if !is_valid_bundle_zai(pz) {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} invalid SF product ZAI {pz}",
                        nuc.zai
                    )));
                }
            }

            // NJOY GROUPR neutron-production matrix diagonal closure:
            // sigma_{s0, g->g} = sigma_{t,g} - sigma_{a,g} + sigma_{(n,2n),g} + 2*sigma_{(n,3n),g} - sum_{g' != g} sigma_{s0, g->g'}
            let s0 = &nuc.scatter_l[0];
            for src_g in 0..g {
                let sig_t = nuc.sigma_inf[idx_t * g + src_g];
                let sig_a = nuc.sigma_inf[idx_a * g + src_g];
                let sig_n2n = nuc.sigma_inf[idx_n2n * g + src_g];
                let sig_n3n = idx_n3n.map_or(0.0, |i| nuc.sigma_inf[i * g + src_g]);
                let off_diag = s0.off_diag_column_sum(src_g);
                let expected_diag = sig_t - sig_a + sig_n2n + 2.0 * sig_n3n - off_diag;
                let actual_diag = s0.diag_entry(src_g);
                if expected_diag < -1e-11 {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} group {src_g} negative implied elastic diagonal {expected_diag}",
                        nuc.zai
                    )));
                }
                let tol = 1e-9 * sig_t.abs().max(1.0);
                if (actual_diag - expected_diag).abs() > tol {
                    return Err(SolverErr::InvalidInput(format!(
                        "nuclide {} group {src_g} scatter_l0 diagonal {actual_diag} != NJOY GROUPR closure {expected_diag}",
                        nuc.zai
                    )));
                }
            }
        }

        Ok(())
    }
}

/// GPU-ready flat SoA macroscopic cross-section field across `n_cells` cells and `n_groups` groups.
/// Layout: `array[cell * n_groups + g]` (and CSR `sig_s0` per cell/global).
#[derive(Clone, Debug, PartialEq)]
pub struct MacroXsField {
    pub n_cells: usize,
    pub n_groups: usize,
    pub delayed_groups: usize,
    pub sig_t: Vec<f64>,
    pub sig_tr: Vec<f64>,
    pub sig_t2: Vec<f64>,
    pub d0: Vec<f64>,
    pub d2: Vec<f64>,
    pub sig_a: Vec<f64>,
    pub nu_sig_f: Vec<f64>,
    pub kappa_prompt_sig_f: Vec<f64>,
    pub kappa_decay_sig_f: Vec<f64>,
    pub chi: Vec<f64>,
    pub chi_p: Vec<f64>,
    pub chi_d: Vec<f64>,   // [n_cells * delayed_groups * n_groups]
    pub beta_i: Vec<f64>,  // [n_cells * delayed_groups]
    pub inv_vel: Vec<f64>, // [n_cells * n_groups]
    pub sig_s0_cells: Vec<CsrMatrixF64>,
}

/// Flat SoA thermal-hydraulic field across channels & axial/radial nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct ThField {
    pub t_eff: Vec<Kelvin>,
    pub t_clad: Vec<Kelvin>,
    pub t_na: Vec<Kelvin>,
    pub rho_na: Vec<f64>,
    pub p_na: Vec<Pascal>,
    pub mdot_ch: Vec<KgPerS>,
    pub boiling_margin: Vec<Kelvin>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoreBoundaryInputs {
    pub t_in: Vec<Kelvin>,
    pub mdot_core: KgPerS,
    pub p_out: Pascal,
    pub z_cr: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FluxVec(pub Vec<f64>);

#[derive(Clone, Debug, PartialEq)]
pub struct FluxSnapshot {
    pub t_s: f64,
    pub zone_flux: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenTol {
    pub k_tol: f64,
    pub flux_tol: f64,
    pub fiss_tol: f64,
    pub inner_floor: f64,
}

impl EigenTol {
    /// Production stopping criteria (`ATOME-SPEC-02` Table 2.1).
    pub const fn production() -> Self {
        Self {
            k_tol: 1.0e-8,
            flux_tol: 1.0e-6,
            fiss_tol: 1.0e-7,
            inner_floor: 1.0e-9,
        }
    }

    /// High-precision Verification Mode stopping criteria (`ATOME-SPEC-02` Sec. 2.1 & ROADMAP M3).
    pub const fn verification() -> Self {
        Self {
            k_tol: 1.0e-13,
            flux_tol: 1.0e-12,
            fiss_tol: 1.0e-12,
            inner_floor: 1.0e-13,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_order_key_edge_cases_and_exhaustive_grid() {
        // Signed zeros normalize to identical key
        assert_eq!(f64_order_key(-0.0), f64_order_key(0.0));

        // Canonical ordered ladder covering extremes, subnormals, normal bounds, and signed zero
        let mut grid: Vec<f64> = vec![
            f64::MIN,
            -1.0e150,
            -1.0e10,
            -1.0,
            -1.0e-12,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1_u64 << 51),
            -f64::from_bits(1),
            0.0,
            f64::from_bits(1),
            f64::from_bits(1_u64 << 51),
            f64::MIN_POSITIVE,
            1.0e-12,
            1.0,
            1.0e10,
            1.0e150,
            f64::MAX,
        ];
        // Add dense log-spaced points across +/- 1e-30..1e30
        for exp in -30..=30 {
            let p = 10.0_f64.powi(exp);
            grid.push(-p);
            grid.push(p);
        }
        grid.sort_by(|a, b| a.total_cmp(b));
        grid.dedup();

        // Exhaustive O(N^2) pairwise order-preservation check
        for &a in &grid {
            for &b in &grid {
                let ka = f64_order_key(a);
                let kb = f64_order_key(b);
                assert_eq!(a < b, ka < kb, "order mismatch for a={a}, b={b}");
                assert_eq!(a == b, ka == kb, "eq mismatch for a={a}, b={b}");
            }
        }
        // Check -0.0 against every grid element
        for &b in &grid {
            assert_eq!((-0.0_f64) < b, f64_order_key(-0.0) < f64_order_key(b));
            assert_eq!((-0.0_f64) == b, f64_order_key(-0.0) == f64_order_key(b));
        }
    }

    struct BundleParts {
        manifest: Manifest,
        inv_vel: Vec<f64>,
        esc: EscapeXsMetadata,
        dh: DecayHeatMetadata,
        sph: Option<Vec<f64>>,
        nucs: Vec<NuclideData>,
    }

    fn minimal_valid_bundle_parts() -> BundleParts {
        let temps = vec![300.0_f64, 900.0];
        let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
        let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t").unwrap();
        let s0_asc = vec![10.0_f64, 100.0];
        let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
        let ln_sigma0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0").unwrap();
        let manifest = Manifest {
            schema_version: "1.0.0".to_string(),
            library_id: "UNIT".to_string(),
            sha256_provenance: "0".repeat(64),
            bundle_sha256: "0".repeat(64),
            njoy_version: "2016.78".to_string(),
            openmc_version: "0.15.0".to_string(),
            hdf5_version: "2.3.0".to_string(),
            energy_bounds_ev: vec![1.0e7, 1.0e-5],
            num_groups: 1,
            delayed_group_count: 1,
            delayed_lambda_s_inv: vec![0.08],
            legendre_order_max: 0,
            allow_upscatter: false,
            temperature_grid_k: temps,
            sqrt_t_grid: sqrt_t,
            sqrt_t_keys,
            sigma0_grid_b_raw: s0_asc.clone(),
            sigma0_grid_b_asc: s0_asc,
            ln_sigma0_grid_asc: ln_s0,
            ln_sigma0_keys,
            sigma0_was_reversed: false,
            region_ids: vec!["core".to_string()],
            rx_names: vec![
                "total".to_string(),
                "absorption".to_string(),
                "fission".to_string(),
                "n2n".to_string(),
            ],
            rx_ss_names: vec!["total".to_string()],
            nuclide_zais: vec![110_230],
        };
        let s0 = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![3.0],
        };
        let na23 = NuclideData {
            zai: 110_230,
            atomic_mass_amu: 22.99,
            decay_lambda_s_inv: 0.0,
            lambda_sf_s_inv: 0.0,
            kappa_prompt_j: 0.0,
            kappa_decay_j: 0.0,
            kappa_capture_j: 1.0e-12,
            sigma_inf: vec![3.1, 0.1, 0.0, 0.0],
            f_factors: vec![1.0; 4],
            scatter_l: vec![s0],
            chi_prompt: vec![0.0],
            chi_delayed: vec![0.0],
            nu_prompt: vec![0.0],
            nu_delayed: vec![0.0],
            decay_branching: DecayBranching {
                mode_id: vec![],
                target_zais: vec![],
                branching_ratios: vec![],
            },
            transmutation_branching: TransmutationBranching {
                rx_id: vec![],
                target_zais: vec![],
                isomeric_ratios: vec![],
            },
            fission_yields: FissionYields {
                incident_energies_ev: vec![],
                product_zais: vec![],
                indep_yields: vec![],
                cum_yields: vec![],
                sf_product_zais: vec![],
                sf_yields: vec![],
            },
        };
        let inv_vel = vec![1.0e-8];
        let esc = EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6],
            dancoff: vec![0.3],
            sigma_e_cm_inv: vec![1.1],
        };
        let dh = DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        };
        BundleParts {
            manifest,
            inv_vel,
            esc,
            dh,
            sph: None,
            nucs: vec![na23],
        }
    }

    #[test]
    fn bundle_try_new_enforces_extended_invariants() {
        // Baseline valid + SF-only fission yields passes
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].fission_yields.sf_product_zais = vec![541_350];
        p.nucs[0].fission_yields.sf_yields = vec![0.06];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_ok()
        );

        // Unsafe region_id rejected
        let mut p = minimal_valid_bundle_parts();
        p.manifest.region_ids = vec!["../bad".to_string()];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Dancoff out of [0, 1] rejected
        let mut p = minimal_valid_bundle_parts();
        p.esc.dancoff = vec![1.2];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Non-positive decay_heat lambda rejected
        let mut p = minimal_valid_bundle_parts();
        p.dh.lambda_h_s_inv = vec![0.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Duplicate ZAIs rejected
        let mut p = minimal_valid_bundle_parts();
        p.manifest.nuclide_zais.push(110_230);
        p.nucs.push(p.nucs[0].clone());
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Mismatched decay_branching lengths rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].decay_branching.mode_id = vec![1];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Invalid target ZAI in transmutation_branching rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![1];
        p.nucs[0].transmutation_branching.target_zais = vec![999_999_999];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Unsupported transmutation rx_id (> 5) or missing optional rx_names rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![6];
        p.nucs[0].transmutation_branching.target_zais = vec![922_350];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![4];
        p.nucs[0].transmutation_branching.target_zais = vec![922_350];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );

        // Mismatched sf_yields length rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].fission_yields.sf_product_zais = vec![541_350];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs).is_err()
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn check_f64_order_key_total_order() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        kani::assume(a.is_finite() && b.is_finite());
        let ka = f64_order_key(a);
        let kb = f64_order_key(b);
        assert_eq!(a < b, ka < kb);
        assert_eq!(a == b, ka == kb);
        assert_eq!(f64_order_key(-0.0), f64_order_key(0.0));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn check_find_bracket_f64_bounds() {
        let a0: f64 = kani::any();
        let a1: f64 = kani::any();
        let a2: f64 = kani::any();
        let x: f64 = kani::any();
        kani::assume(a0.is_finite() && a1.is_finite() && a2.is_finite());
        kani::assume(a0 < a1 && a1 < a2);
        let axis = [a0, a1, a2];
        let keys = [f64_order_key(a0), f64_order_key(a1), f64_order_key(a2)];
        match find_bracket_f64(&axis, &keys, x) {
            Ok((lo, hi)) => {
                assert!(x.is_finite());
                assert!(lo < hi && hi == lo + 1 && hi < axis.len());
            }
            Err(_) => {
                assert!(!x.is_finite());
            }
        }
    }
}
