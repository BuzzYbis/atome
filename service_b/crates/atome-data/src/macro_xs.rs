// SPDX-License-Identifier: MIT

//! State-indexed macroscopic cross-section field (`MacroXsField`) and builders.
//!
//! Stores per-group and per-delayed-family arrays compactly over `0..n_states` unique
//! material/TH/burnup states, with a `cell_to_state: Vec<u32>` indirection table mapping
//! every spatial cell (`0..n_cells`) to its state index. For Superphénix 33-group cores
//! (`330,840` `Tri(2)` cells across `10` isothermal regions or `13,785` coupled TH states),
//! this reduces `MacroXsField` heap memory by `23x–1,280x` with zero numerical approximation.

use std::sync::Arc;

use atome_kernel::cast::{u32_to_usize, usize_to_u32};

use crate::{CsrMatrixF64, DataError};

// - structures section                                                               - //

/// Single unique macroscopic cross-section state across `G` energy groups and `I` delayed families.
#[derive(Clone, Debug, PartialEq)]
pub struct MacroXsState {
    /// Total macroscopic cross section (`[G]`) `[cm^-1]`.
    pub sig_t: Vec<f64>,
    /// Transport-corrected macroscopic cross section (`[G]`) `[cm^-1]`.
    pub sig_tr: Vec<f64>,
    /// Second-moment `P2` total cross section (`[G]`) `[cm^-1]`.
    pub sig_t2: Vec<f64>,
    /// Zeroth-moment diffusion coefficient (`[G]`) `[cm]`.
    pub d0: Vec<f64>,
    /// Second-moment diffusion coefficient (`[G]`) `[cm]`.
    pub d2: Vec<f64>,
    /// Macroscopic absorption cross section (`[G]`) `[cm^-1]`.
    pub sig_a: Vec<f64>,
    /// Macroscopic fission neutron production `nu * Sigma_f` (`[G]`) `[cm^-1]`.
    pub nu_sig_f: Vec<f64>,
    /// Prompt fission energy production `kappa_p * Sigma_f` (`[G]`) `[J cm^-1]`.
    pub kappa_prompt_sig_f: Vec<f64>,
    /// Decay fission energy production `kappa_d * Sigma_f` (`[G]`) `[J cm^-1]`.
    pub kappa_decay_sig_f: Vec<f64>,
    /// Steady total fission spectrum (`[G]`).
    pub chi: Vec<f64>,
    /// Prompt fission spectrum (`[G]`).
    pub chi_p: Vec<f64>,
    /// Delayed fission spectrum (`[delayed_groups * G]`).
    pub chi_d: Vec<f64>,
    /// Effective family-wise delayed fractions (`[delayed_groups]`).
    pub beta_i: Vec<f64>,
    /// Inverse neutron speeds `1 / v` (`[G]`) `[s cm^-1]`.
    pub inv_vel: Vec<f64>,
    /// Isotropic `P0` group-to-group scattering CSR matrix (`G x G`).
    pub sig_s0: Arc<CsrMatrixF64>,
}

impl MacroXsState {
    // constructors

    /// Allocates a zero-initialized single state for `n_groups` and `delayed_groups`.
    #[must_use]
    pub fn zeros(n_groups: usize, delayed_groups: usize) -> Self {
        let ng_u32 = u32::try_from(n_groups).unwrap_or(u32::MAX);
        let empty_s0 = CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr: vec![0_u32; n_groups + 1],
            indices: Vec::new(),
            values: Vec::new(),
        };
        Self {
            sig_t: vec![0.0; n_groups],
            sig_tr: vec![0.0; n_groups],
            sig_t2: vec![0.0; n_groups],
            d0: vec![0.0; n_groups],
            d2: vec![0.0; n_groups],
            sig_a: vec![0.0; n_groups],
            nu_sig_f: vec![0.0; n_groups],
            kappa_prompt_sig_f: vec![0.0; n_groups],
            kappa_decay_sig_f: vec![0.0; n_groups],
            chi: vec![0.0; n_groups],
            chi_p: vec![0.0; n_groups],
            chi_d: vec![0.0; delayed_groups * n_groups],
            beta_i: vec![0.0; delayed_groups],
            inv_vel: vec![0.0; n_groups],
            sig_s0: Arc::new(empty_s0),
        }
    }
}

/// Flat `SoA` macroscopic cross-section arrays for constructing a [`MacroXsField`]
/// (indexed by `state * n_groups + g` for `from_state_arrays`, or `cell * n_groups + g`
/// for `from_cell_arrays`).
#[derive(Clone, Debug, PartialEq)]
pub struct MacroXsArrays {
    /// Total macroscopic cross section (`flat [N * G]`) `[cm^-1]`.
    pub sig_t: Vec<f64>,
    /// Transport-corrected macroscopic cross section (`flat [N * G]`) `[cm^-1]`.
    pub sig_tr: Vec<f64>,
    /// Second-moment `P2` total cross section (`flat [N * G]`) `[cm^-1]`.
    pub sig_t2: Vec<f64>,
    /// Zeroth-moment diffusion coefficient (`flat [N * G]`) `[cm]`.
    pub d0: Vec<f64>,
    /// Second-moment diffusion coefficient (`flat [N * G]`) `[cm]`.
    pub d2: Vec<f64>,
    /// Macroscopic absorption cross section (`flat [N * G]`) `[cm^-1]`.
    pub sig_a: Vec<f64>,
    /// Macroscopic fission neutron production `nu * Sigma_f` (`flat [N * G]`) `[cm^-1]`.
    pub nu_sig_f: Vec<f64>,
    /// Prompt fission energy production `kappa_p * Sigma_f` (`flat [N * G]`) `[J cm^-1]`.
    pub kappa_prompt_sig_f: Vec<f64>,
    /// Decay fission energy production `kappa_d * Sigma_f` (`flat [N * G]`) `[J cm^-1]`.
    pub kappa_decay_sig_f: Vec<f64>,
    /// Steady total fission spectrum (`flat [N * G]`).
    pub chi: Vec<f64>,
    /// Prompt fission spectrum (`flat [N * G]`).
    pub chi_p: Vec<f64>,
    /// Delayed fission spectrum (`flat [N * delayed_groups * G]`).
    pub chi_d: Vec<f64>,
    /// Effective family-wise delayed fractions (`flat [N * delayed_groups]`).
    pub beta_i: Vec<f64>,
    /// Inverse neutron speeds `1 / v` (`flat [N * G]`) `[s cm^-1]`.
    pub inv_vel: Vec<f64>,
    /// Isotropic `P0` group-to-group scattering CSR matrices (`len == N`).
    pub sig_s0: Vec<Arc<CsrMatrixF64>>,
}

impl MacroXsArrays {
    // constructors

    /// Pre-allocates empty flat `SoA` vectors with capacity for `n_states` states.
    #[must_use]
    pub fn with_capacity(
        n_states: usize,
        n_groups: usize,
        delayed_groups: usize,
    ) -> Self {
        let sg = n_states.saturating_mul(n_groups);
        let sd = n_states.saturating_mul(delayed_groups);
        let sdg = sd.saturating_mul(n_groups);
        Self {
            sig_t: Vec::with_capacity(sg),
            sig_tr: Vec::with_capacity(sg),
            sig_t2: Vec::with_capacity(sg),
            d0: Vec::with_capacity(sg),
            d2: Vec::with_capacity(sg),
            sig_a: Vec::with_capacity(sg),
            nu_sig_f: Vec::with_capacity(sg),
            kappa_prompt_sig_f: Vec::with_capacity(sg),
            kappa_decay_sig_f: Vec::with_capacity(sg),
            chi: Vec::with_capacity(sg),
            chi_p: Vec::with_capacity(sg),
            chi_d: Vec::with_capacity(sdg),
            beta_i: Vec::with_capacity(sd),
            inv_vel: Vec::with_capacity(sg),
            sig_s0: Vec::with_capacity(n_states),
        }
    }

    /// Allocates zero-initialized flat `SoA` arrays for `n_states` states (with empty CSR `sig_s0`).
    #[must_use]
    pub fn zeros(n_states: usize, n_groups: usize, delayed_groups: usize) -> Self {
        let sg = n_states * n_groups;
        let sd = n_states * delayed_groups;
        let sdg = sd * n_groups;
        let ng_u32 = u32::try_from(n_groups).unwrap_or(u32::MAX);
        let empty_s0 = Arc::new(CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr: vec![0_u32; n_groups + 1],
            indices: Vec::new(),
            values: Vec::new(),
        });
        Self {
            sig_t: vec![0.0; sg],
            sig_tr: vec![0.0; sg],
            sig_t2: vec![0.0; sg],
            d0: vec![0.0; sg],
            d2: vec![0.0; sg],
            sig_a: vec![0.0; sg],
            nu_sig_f: vec![0.0; sg],
            kappa_prompt_sig_f: vec![0.0; sg],
            kappa_decay_sig_f: vec![0.0; sg],
            chi: vec![0.0; sg],
            chi_p: vec![0.0; sg],
            chi_d: vec![0.0; sdg],
            beta_i: vec![0.0; sd],
            inv_vel: vec![0.0; sg],
            sig_s0: vec![empty_s0; n_states],
        }
    }
}

/// GPU-ready state-indexed flat `SoA` macroscopic cross-section field across `n_cells` cells,
/// `n_states` unique material/TH states, and `n_groups` energy groups.
///
/// Layout: `array[state * n_groups + g]` where `state = cell_to_state[cell] as usize`.
#[derive(Clone, Debug, PartialEq)]
pub struct MacroXsField {
    /// Number of spatial cells (`== cell_to_state.len()`).
    pub n_cells: usize,
    /// Number of energy groups `G`.
    pub n_groups: usize,
    /// Number of delayed precursor families `I`.
    pub delayed_groups: usize,
    /// Cell-to-state index map (`len == n_cells`, every entry `< n_states()`).
    cell_to_state: Vec<u32>,
    /// Total macroscopic cross section (`flat [n_states * G]`) `[cm^-1]`.
    sig_t: Vec<f64>,
    /// Transport-corrected macroscopic cross section (`flat [n_states * G]`) `[cm^-1]`.
    sig_tr: Vec<f64>,
    /// Second-moment `P2` total cross section (`flat [n_states * G]`) `[cm^-1]`.
    sig_t2: Vec<f64>,
    /// Zeroth-moment diffusion coefficient (`flat [n_states * G]`) `[cm]`.
    d0: Vec<f64>,
    /// Second-moment diffusion coefficient (`flat [n_states * G]`) `[cm]`.
    d2: Vec<f64>,
    /// Macroscopic absorption cross section (`flat [n_states * G]`) `[cm^-1]`.
    sig_a: Vec<f64>,
    /// Macroscopic fission neutron production `nu * Sigma_f` (`flat [n_states * G]`) `[cm^-1]`.
    nu_sig_f: Vec<f64>,
    /// Prompt fission energy production `kappa_p * Sigma_f` (`flat [n_states * G]`) `[J cm^-1]`.
    kappa_prompt_sig_f: Vec<f64>,
    /// Decay fission energy production `kappa_d * Sigma_f` (`flat [n_states * G]`) `[J cm^-1]`.
    kappa_decay_sig_f: Vec<f64>,
    /// Steady total fission spectrum (`flat [n_states * G]`).
    chi: Vec<f64>,
    /// Prompt fission spectrum (`flat [n_states * G]`).
    chi_p: Vec<f64>,
    /// Delayed fission spectrum (`flat [n_states * delayed_groups * G]`).
    chi_d: Vec<f64>,
    /// Effective family-wise delayed fractions (`flat [n_states * delayed_groups]`).
    beta_i: Vec<f64>,
    /// Inverse neutron speeds `1 / v` (`flat [n_states * G]`) `[s cm^-1]`.
    inv_vel: Vec<f64>,
    /// Per-state isotropic `P0` group-to-group scattering CSR matrices (`len == n_states`).
    sig_s0_states: Vec<Arc<CsrMatrixF64>>,
}

impl MacroXsField {
    // constructors

    /// Pre-allocates an empty builder field with capacity for `state_cap` unique states and
    /// `cell_cap` cells. Populate via [`Self::push_state`], [`Self::push_cell_state`], or
    /// [`Self::push_state_and_cell`].
    #[must_use]
    pub fn with_capacity(
        state_cap: usize,
        cell_cap: usize,
        n_groups: usize,
        delayed_groups: usize,
    ) -> Self {
        let a = MacroXsArrays::with_capacity(state_cap, n_groups, delayed_groups);
        Self {
            n_cells: 0,
            n_groups,
            delayed_groups,
            cell_to_state: Vec::with_capacity(cell_cap),
            sig_t: a.sig_t,
            sig_tr: a.sig_tr,
            sig_t2: a.sig_t2,
            d0: a.d0,
            d2: a.d2,
            sig_a: a.sig_a,
            nu_sig_f: a.nu_sig_f,
            kappa_prompt_sig_f: a.kappa_prompt_sig_f,
            kappa_decay_sig_f: a.kappa_decay_sig_f,
            chi: a.chi,
            chi_p: a.chi_p,
            chi_d: a.chi_d,
            beta_i: a.beta_i,
            inv_vel: a.inv_vel,
            sig_s0_states: a.sig_s0,
        }
    }

    /// Constructs a validated state-indexed [`MacroXsField`] from `cell_to_state` (`len == n_cells`)
    /// and flat state-indexed [`MacroXsArrays`] (`n_states == arrays.sig_s0.len()`).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any array length mismatches `n_states` or any
    /// `cell_to_state` entry is `>= n_states`.
    pub fn from_state_arrays(
        cell_to_state: Vec<u32>,
        n_groups: usize,
        delayed_groups: usize,
        arrays: MacroXsArrays,
    ) -> Result<Self, DataError> {
        let out = Self {
            n_cells: cell_to_state.len(),
            n_groups,
            delayed_groups,
            cell_to_state,
            sig_t: arrays.sig_t,
            sig_tr: arrays.sig_tr,
            sig_t2: arrays.sig_t2,
            d0: arrays.d0,
            d2: arrays.d2,
            sig_a: arrays.sig_a,
            nu_sig_f: arrays.nu_sig_f,
            kappa_prompt_sig_f: arrays.kappa_prompt_sig_f,
            kappa_decay_sig_f: arrays.kappa_decay_sig_f,
            chi: arrays.chi,
            chi_p: arrays.chi_p,
            chi_d: arrays.chi_d,
            beta_i: arrays.beta_i,
            inv_vel: arrays.inv_vel,
            sig_s0_states: arrays.sig_s0,
        };
        out.validate_shapes()?;
        Ok(out)
    }

    /// Constructs a 1-to-1 cell-indexed [`MacroXsField`] (`cell_to_state[c] == c`) from flat
    /// per-cell [`MacroXsArrays`].
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `n_cells` exceeds `u32::MAX` or any array length
    /// mismatches `n_cells`.
    pub fn from_cell_arrays(
        n_cells: usize,
        n_groups: usize,
        delayed_groups: usize,
        arrays: MacroXsArrays,
    ) -> Result<Self, DataError> {
        let mut cell_to_state = Vec::with_capacity(n_cells);
        for c in 0..n_cells {
            cell_to_state.push(usize_to_u32(c)?);
        }
        Self::from_state_arrays(cell_to_state, n_groups, delayed_groups, arrays)
    }

    /// Constructs a compact state-indexed [`MacroXsField`] from `states` and `cell_to_state`.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any state array has inconsistent length or any
    /// `cell_to_state` entry is `>= states.len()`.
    pub fn from_states(
        cell_to_state: Vec<u32>,
        n_groups: usize,
        delayed_groups: usize,
        states: &[MacroXsState],
    ) -> Result<Self, DataError> {
        let n_states = states.len();
        let mut a = MacroXsArrays::with_capacity(n_states, n_groups, delayed_groups);
        let idg = delayed_groups.checked_mul(n_groups).ok_or_else(|| {
            DataError::InvalidInput("delayed_groups * n_groups overflow".to_string())
        })?;
        for (s_idx, st) in states.iter().enumerate() {
            if st.sig_t.len() != n_groups
                || st.sig_tr.len() != n_groups
                || st.sig_t2.len() != n_groups
                || st.d0.len() != n_groups
                || st.d2.len() != n_groups
                || st.sig_a.len() != n_groups
                || st.nu_sig_f.len() != n_groups
                || st.kappa_prompt_sig_f.len() != n_groups
                || st.kappa_decay_sig_f.len() != n_groups
                || st.chi.len() != n_groups
                || st.chi_p.len() != n_groups
                || st.chi_d.len() != idg
                || st.beta_i.len() != delayed_groups
                || st.inv_vel.len() != n_groups
            {
                return Err(DataError::InvalidInput(format!(
                    "MacroXsState[{s_idx}] array length mismatch for G={n_groups}, I={delayed_groups}"
                )));
            }
            a.sig_t.extend_from_slice(&st.sig_t);
            a.sig_tr.extend_from_slice(&st.sig_tr);
            a.sig_t2.extend_from_slice(&st.sig_t2);
            a.d0.extend_from_slice(&st.d0);
            a.d2.extend_from_slice(&st.d2);
            a.sig_a.extend_from_slice(&st.sig_a);
            a.nu_sig_f.extend_from_slice(&st.nu_sig_f);
            a.kappa_prompt_sig_f
                .extend_from_slice(&st.kappa_prompt_sig_f);
            a.kappa_decay_sig_f.extend_from_slice(&st.kappa_decay_sig_f);
            a.chi.extend_from_slice(&st.chi);
            a.chi_p.extend_from_slice(&st.chi_p);
            a.chi_d.extend_from_slice(&st.chi_d);
            a.beta_i.extend_from_slice(&st.beta_i);
            a.inv_vel.extend_from_slice(&st.inv_vel);
            a.sig_s0.push(Arc::clone(&st.sig_s0));
        }
        Self::from_state_arrays(cell_to_state, n_groups, delayed_groups, a)
    }

    /// Constructs a uniform 1-state [`MacroXsField`] shared across `n_cells` cells (`O(1)` XS RAM).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `state` arrays mismatch `(n_groups, delayed_groups)`.
    pub fn from_single_state(
        n_cells: usize,
        n_groups: usize,
        delayed_groups: usize,
        state: MacroXsState,
    ) -> Result<Self, DataError> {
        Self::from_states(vec![0_u32; n_cells], n_groups, delayed_groups, &[state])
    }

    /// Packs a slice of single-state [`MacroXsField`]s (`states[s].n_states() == 1`) into one
    /// compact state-indexed [`MacroXsField`] mapped by `cell_to_state`, without duplicating
    /// per-cell data.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `states` is empty (when `cell_to_state` is non-empty),
    /// any element has `n_states() != 1` or mismatched `(n_groups, delayed_groups)`, or any
    /// `cell_to_state` entry is out of range.
    pub fn from_one_cell_fields(
        cell_to_state: Vec<u32>,
        states: &[Self],
    ) -> Result<Self, DataError> {
        let Some(first) = states.first() else {
            return Err(DataError::InvalidInput(
                "from_one_cell_fields requires at least one state".to_string(),
            ));
        };
        let ng = first.n_groups;
        let idel = first.delayed_groups;
        let mut a = MacroXsArrays::with_capacity(states.len(), ng, idel);
        for (idx, st) in states.iter().enumerate() {
            if st.n_states() != 1 || st.n_groups != ng || st.delayed_groups != idel {
                return Err(DataError::InvalidInput(format!(
                    "from_one_cell_fields state[{idx}] must have 1 state and matching G={ng}, I={idel}"
                )));
            }
            a.sig_t.extend_from_slice(&st.sig_t);
            a.sig_tr.extend_from_slice(&st.sig_tr);
            a.sig_t2.extend_from_slice(&st.sig_t2);
            a.d0.extend_from_slice(&st.d0);
            a.d2.extend_from_slice(&st.d2);
            a.sig_a.extend_from_slice(&st.sig_a);
            a.nu_sig_f.extend_from_slice(&st.nu_sig_f);
            a.kappa_prompt_sig_f
                .extend_from_slice(&st.kappa_prompt_sig_f);
            a.kappa_decay_sig_f.extend_from_slice(&st.kappa_decay_sig_f);
            a.chi.extend_from_slice(&st.chi);
            a.chi_p.extend_from_slice(&st.chi_p);
            a.chi_d.extend_from_slice(&st.chi_d);
            a.beta_i.extend_from_slice(&st.beta_i);
            a.inv_vel.extend_from_slice(&st.inv_vel);
            a.sig_s0.push(Arc::clone(&st.sig_s0_states[0]));
        }
        Self::from_state_arrays(cell_to_state, ng, idel, a)
    }

    /// Broadcasts a single-state [`MacroXsField`] uniformly across `n_cells` cells (`O(1)` XS RAM).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `one_cell.n_states() != 1`.
    pub fn uniform_from_one_cell(
        n_cells: usize,
        one_cell: &Self,
    ) -> Result<Self, DataError> {
        if one_cell.n_states() != 1 {
            return Err(DataError::InvalidInput(format!(
                "uniform_from_one_cell requires 1 state, got {}",
                one_cell.n_states()
            )));
        }
        let mut out = one_cell.clone();
        out.n_cells = n_cells;
        out.cell_to_state = vec![0_u32; n_cells];
        Ok(out)
    }

    /// Clones state tables with a new `cell_to_state` mapping (`len == new_n_cells`).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any entry in `cell_to_state` is `>= self.n_states()`.
    pub fn with_cell_to_state(&self, cell_to_state: Vec<u32>) -> Result<Self, DataError> {
        let n_states = self.n_states();
        if cell_to_state.iter().any(|&s| u32_to_usize(s) >= n_states) {
            return Err(DataError::InvalidInput(format!(
                "cell_to_state entry out of bounds for n_states={n_states}"
            )));
        }
        let mut out = self.clone();
        out.n_cells = cell_to_state.len();
        out.cell_to_state = cell_to_state;
        Ok(out)
    }

    // functions

    /// Validates all internal state-table array lengths and `cell_to_state` index bounds.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any dimension overflows, any array mismatches
    /// `n_states`, `cell_to_state.len() != self.n_cells`, or any state index is `>= n_states`.
    pub fn validate_shapes(&self) -> Result<(), DataError> {
        let n_states = self.sig_s0_states.len();
        if self.cell_to_state.len() != self.n_cells {
            return Err(DataError::InvalidInput(format!(
                "MacroXsField cell_to_state len {} != n_cells {}",
                self.cell_to_state.len(),
                self.n_cells
            )));
        }
        if self.n_cells > 0 && n_states == 0 {
            return Err(DataError::InvalidInput(
                "MacroXsField has n_cells > 0 with 0 states".to_string(),
            ));
        }
        if self
            .cell_to_state
            .iter()
            .any(|&s| u32_to_usize(s) >= n_states)
        {
            return Err(DataError::InvalidInput(format!(
                "MacroXsField cell_to_state contains index >= n_states ({n_states})"
            )));
        }
        let sg = n_states.checked_mul(self.n_groups).ok_or_else(|| {
            DataError::InvalidInput(
                "MacroXsField n_states * n_groups overflow".to_string(),
            )
        })?;
        let sd = n_states.checked_mul(self.delayed_groups).ok_or_else(|| {
            DataError::InvalidInput(
                "MacroXsField n_states * delayed_groups overflow".to_string(),
            )
        })?;
        let sdg = sd.checked_mul(self.n_groups).ok_or_else(|| {
            DataError::InvalidInput(
                "MacroXsField n_states * delayed_groups * n_groups overflow".to_string(),
            )
        })?;
        if self.sig_t.len() != sg
            || self.sig_tr.len() != sg
            || self.sig_t2.len() != sg
            || self.d0.len() != sg
            || self.d2.len() != sg
            || self.sig_a.len() != sg
            || self.nu_sig_f.len() != sg
            || self.kappa_prompt_sig_f.len() != sg
            || self.kappa_decay_sig_f.len() != sg
            || self.chi.len() != sg
            || self.chi_p.len() != sg
            || self.chi_d.len() != sdg
            || self.beta_i.len() != sd
            || self.inv_vel.len() != sg
        {
            return Err(DataError::InvalidInput(format!(
                "MacroXsField state array length mismatch for n_states={n_states}, G={}, I={}",
                self.n_groups, self.delayed_groups
            )));
        }
        Ok(())
    }

    /// Number of unique macroscopic states stored in this field.
    #[inline]
    #[must_use]
    pub fn n_states(&self) -> usize {
        self.sig_s0_states.len()
    }

    /// Cell-to-state index map (`len == n_cells`).
    #[inline]
    #[must_use]
    pub fn cell_to_state(&self) -> &[u32] {
        &self.cell_to_state
    }

    /// Resolves spatial `cell` (`0..n_cells`) to its unique state index (`0..n_states()`).
    #[inline]
    #[must_use]
    pub fn state_of_cell(&self, cell: usize) -> usize {
        u32_to_usize(self.cell_to_state[cell])
    }

    /// Materializes a flat cell-major `[n_cells * per_state_len]` buffer from a state-indexed
    /// slice `[n_states * per_state_len]` (used at GPU-upload / operator-assembly boundaries).
    #[must_use]
    pub fn expand_state_array(
        &self,
        state_arr: &[f64],
        per_state_len: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n_cells * per_state_len);
        for &s in &self.cell_to_state {
            let off = u32_to_usize(s) * per_state_len;
            out.extend_from_slice(&state_arr[off..off + per_state_len]);
        }
        out
    }

    /// Estimated heap memory footprint in bytes (state tables + `cell_to_state` + `sig_s0` CSRs).
    #[must_use]
    pub fn estimated_heap_bytes(&self) -> usize {
        let f64_elems = self.sig_t.len()
            + self.sig_tr.len()
            + self.sig_t2.len()
            + self.d0.len()
            + self.d2.len()
            + self.sig_a.len()
            + self.nu_sig_f.len()
            + self.kappa_prompt_sig_f.len()
            + self.kappa_decay_sig_f.len()
            + self.chi.len()
            + self.chi_p.len()
            + self.chi_d.len()
            + self.beta_i.len()
            + self.inv_vel.len();
        let csr_bytes: usize = self
            .sig_s0_states
            .iter()
            .map(|m| {
                m.indptr.len() * std::mem::size_of::<u32>()
                    + m.indices.len() * std::mem::size_of::<u32>()
                    + m.values.len() * std::mem::size_of::<f64>()
            })
            .sum();
        self.cell_to_state.len() * std::mem::size_of::<u32>()
            + f64_elems * std::mem::size_of::<f64>()
            + self.sig_s0_states.len() * std::mem::size_of::<Arc<CsrMatrixF64>>()
            + csr_bytes
    }

    // -- per-cell scalar accessors --

    /// Total macroscopic cross section `Sigma_t(cell, g)` `[cm^-1]`.
    #[inline]
    #[must_use]
    pub fn sig_t(&self, cell: usize, g: usize) -> f64 {
        self.sig_t[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Transport-corrected macroscopic cross section `Sigma_tr(cell, g)` `[cm^-1]`.
    #[inline]
    #[must_use]
    pub fn sig_tr(&self, cell: usize, g: usize) -> f64 {
        self.sig_tr[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Second-moment `P2` total cross section `Sigma_t2(cell, g)` `[cm^-1]`.
    #[inline]
    #[must_use]
    pub fn sig_t2(&self, cell: usize, g: usize) -> f64 {
        self.sig_t2[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Zeroth-moment diffusion coefficient `D0(cell, g)` `[cm]`.
    #[inline]
    #[must_use]
    pub fn d0(&self, cell: usize, g: usize) -> f64 {
        self.d0[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Second-moment diffusion coefficient `D2(cell, g)` `[cm]`.
    #[inline]
    #[must_use]
    pub fn d2(&self, cell: usize, g: usize) -> f64 {
        self.d2[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Macroscopic absorption cross section `Sigma_a(cell, g)` `[cm^-1]`.
    #[inline]
    #[must_use]
    pub fn sig_a(&self, cell: usize, g: usize) -> f64 {
        self.sig_a[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Macroscopic fission neutron production `nu * Sigma_f(cell, g)` `[cm^-1]`.
    #[inline]
    #[must_use]
    pub fn nu_sig_f(&self, cell: usize, g: usize) -> f64 {
        self.nu_sig_f[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Prompt fission energy production `kappa_p * Sigma_f(cell, g)` `[J cm^-1]`.
    #[inline]
    #[must_use]
    pub fn kappa_prompt_sig_f(&self, cell: usize, g: usize) -> f64 {
        self.kappa_prompt_sig_f[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Decay fission energy production `kappa_d * Sigma_f(cell, g)` `[J cm^-1]`.
    #[inline]
    #[must_use]
    pub fn kappa_decay_sig_f(&self, cell: usize, g: usize) -> f64 {
        self.kappa_decay_sig_f[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Steady total fission spectrum `chi(cell, g)`.
    #[inline]
    #[must_use]
    pub fn chi(&self, cell: usize, g: usize) -> f64 {
        self.chi[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Prompt fission spectrum `chi_p(cell, g)`.
    #[inline]
    #[must_use]
    pub fn chi_p(&self, cell: usize, g: usize) -> f64 {
        self.chi_p[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Delayed fission spectrum `chi_d(cell, d, g)`.
    #[inline]
    #[must_use]
    pub fn chi_d(&self, cell: usize, d: usize, g: usize) -> f64 {
        let s = self.state_of_cell(cell);
        self.chi_d[(s * self.delayed_groups + d) * self.n_groups + g]
    }

    /// Effective family-wise delayed fraction `beta_i(cell, d)`.
    #[inline]
    #[must_use]
    pub fn beta_i(&self, cell: usize, d: usize) -> f64 {
        self.beta_i[self.state_of_cell(cell) * self.delayed_groups + d]
    }

    /// Inverse neutron speed `1 / v(cell, g)` `[s cm^-1]`.
    #[inline]
    #[must_use]
    pub fn inv_vel(&self, cell: usize, g: usize) -> f64 {
        self.inv_vel[self.state_of_cell(cell) * self.n_groups + g]
    }

    /// Isotropic `P0` group-to-group scattering CSR matrix for `cell`.
    #[inline]
    #[must_use]
    pub fn sig_s0_cell(&self, cell: usize) -> &Arc<CsrMatrixF64> {
        &self.sig_s0_states[self.state_of_cell(cell)]
    }

    // -- per-cell slice accessors --

    /// Slice `Sigma_t(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_sig_t(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.sig_t[off..off + self.n_groups]
    }

    /// Slice `Sigma_tr(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_sig_tr(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.sig_tr[off..off + self.n_groups]
    }

    /// Slice `Sigma_t2(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_sig_t2(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.sig_t2[off..off + self.n_groups]
    }

    /// Slice `D0(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_d0(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.d0[off..off + self.n_groups]
    }

    /// Slice `D2(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_d2(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.d2[off..off + self.n_groups]
    }

    /// Slice `Sigma_a(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_sig_a(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.sig_a[off..off + self.n_groups]
    }

    /// Slice `nu * Sigma_f(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_nu_sig_f(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.nu_sig_f[off..off + self.n_groups]
    }

    /// Slice `kappa_p * Sigma_f(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_kappa_prompt_sig_f(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.kappa_prompt_sig_f[off..off + self.n_groups]
    }

    /// Slice `kappa_d * Sigma_f(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_kappa_decay_sig_f(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.kappa_decay_sig_f[off..off + self.n_groups]
    }

    /// Slice `chi(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_chi(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.chi[off..off + self.n_groups]
    }

    /// Slice `chi_p(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_chi_p(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.chi_p[off..off + self.n_groups]
    }

    /// Slice `chi_d(cell, 0..I*G)`.
    #[inline]
    #[must_use]
    pub fn cell_chi_d(&self, cell: usize) -> &[f64] {
        let span = self.delayed_groups * self.n_groups;
        let off = self.state_of_cell(cell) * span;
        &self.chi_d[off..off + span]
    }

    /// Slice `beta_i(cell, 0..I)`.
    #[inline]
    #[must_use]
    pub fn cell_beta_i(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.delayed_groups;
        &self.beta_i[off..off + self.delayed_groups]
    }

    /// Slice `1 / v(cell, 0..G)`.
    #[inline]
    #[must_use]
    pub fn cell_inv_vel(&self, cell: usize) -> &[f64] {
        let off = self.state_of_cell(cell) * self.n_groups;
        &self.inv_vel[off..off + self.n_groups]
    }

    // -- flat state-indexed slice accessors --

    /// Flat `[n_states * G]` total cross sections.
    #[inline]
    #[must_use]
    pub fn state_sig_t(&self) -> &[f64] {
        &self.sig_t
    }

    /// Flat `[n_states * G]` transport cross sections.
    #[inline]
    #[must_use]
    pub fn state_sig_tr(&self) -> &[f64] {
        &self.sig_tr
    }

    /// Flat `[n_states * G]` `P2` total cross sections.
    #[inline]
    #[must_use]
    pub fn state_sig_t2(&self) -> &[f64] {
        &self.sig_t2
    }

    /// Flat `[n_states * G]` `D0` diffusion coefficients.
    #[inline]
    #[must_use]
    pub fn state_d0(&self) -> &[f64] {
        &self.d0
    }

    /// Flat `[n_states * G]` `D2` diffusion coefficients.
    #[inline]
    #[must_use]
    pub fn state_d2(&self) -> &[f64] {
        &self.d2
    }

    /// Flat `[n_states * G]` absorption cross sections.
    #[inline]
    #[must_use]
    pub fn state_sig_a(&self) -> &[f64] {
        &self.sig_a
    }

    /// Flat `[n_states * G]` fission neutron production `nu * Sigma_f`.
    #[inline]
    #[must_use]
    pub fn state_nu_sig_f(&self) -> &[f64] {
        &self.nu_sig_f
    }

    /// Flat `[n_states * G]` prompt fission energy production.
    #[inline]
    #[must_use]
    pub fn state_kappa_prompt_sig_f(&self) -> &[f64] {
        &self.kappa_prompt_sig_f
    }

    /// Flat `[n_states * G]` decay fission energy production.
    #[inline]
    #[must_use]
    pub fn state_kappa_decay_sig_f(&self) -> &[f64] {
        &self.kappa_decay_sig_f
    }

    /// Flat `[n_states * G]` steady total fission spectrum.
    #[inline]
    #[must_use]
    pub fn state_chi(&self) -> &[f64] {
        &self.chi
    }

    /// Flat `[n_states * G]` prompt fission spectrum.
    #[inline]
    #[must_use]
    pub fn state_chi_p(&self) -> &[f64] {
        &self.chi_p
    }

    /// Flat `[n_states * delayed_groups * G]` delayed fission spectrum.
    #[inline]
    #[must_use]
    pub fn state_chi_d(&self) -> &[f64] {
        &self.chi_d
    }

    /// Flat `[n_states * delayed_groups]` effective delayed fractions.
    #[inline]
    #[must_use]
    pub fn state_beta_i(&self) -> &[f64] {
        &self.beta_i
    }

    /// Flat `[n_states * G]` inverse neutron speeds.
    #[inline]
    #[must_use]
    pub fn state_inv_vel(&self) -> &[f64] {
        &self.inv_vel
    }

    /// Per-state isotropic `P0` scattering CSR matrices (`len == n_states`).
    #[inline]
    #[must_use]
    pub fn state_sig_s0(&self) -> &[Arc<CsrMatrixF64>] {
        &self.sig_s0_states
    }

    // -- mutable state-table accessors & incremental builders --

    /// Mutable flat `[n_states * G]` total cross sections.
    #[inline]
    pub fn state_sig_t_mut(&mut self) -> &mut [f64] {
        &mut self.sig_t
    }

    /// Mutable flat `[n_states * G]` transport cross sections.
    #[inline]
    pub fn state_sig_tr_mut(&mut self) -> &mut [f64] {
        &mut self.sig_tr
    }

    /// Mutable flat `[n_states * G]` `P2` total cross sections.
    #[inline]
    pub fn state_sig_t2_mut(&mut self) -> &mut [f64] {
        &mut self.sig_t2
    }

    /// Mutable flat `[n_states * G]` `D0` diffusion coefficients.
    #[inline]
    pub fn state_d0_mut(&mut self) -> &mut [f64] {
        &mut self.d0
    }

    /// Mutable flat `[n_states * G]` `D2` diffusion coefficients.
    #[inline]
    pub fn state_d2_mut(&mut self) -> &mut [f64] {
        &mut self.d2
    }

    /// Mutable flat `[n_states * G]` absorption cross sections.
    #[inline]
    pub fn state_sig_a_mut(&mut self) -> &mut [f64] {
        &mut self.sig_a
    }

    /// Mutable flat `[n_states * G]` fission neutron production `nu * Sigma_f`.
    #[inline]
    pub fn state_nu_sig_f_mut(&mut self) -> &mut [f64] {
        &mut self.nu_sig_f
    }

    /// Mutable flat `[n_states * G]` prompt fission energy production.
    #[inline]
    pub fn state_kappa_prompt_sig_f_mut(&mut self) -> &mut [f64] {
        &mut self.kappa_prompt_sig_f
    }

    /// Mutable flat `[n_states * G]` decay fission energy production.
    #[inline]
    pub fn state_kappa_decay_sig_f_mut(&mut self) -> &mut [f64] {
        &mut self.kappa_decay_sig_f
    }

    /// Mutable flat `[n_states * G]` steady total fission spectrum.
    #[inline]
    pub fn state_chi_mut(&mut self) -> &mut [f64] {
        &mut self.chi
    }

    /// Mutable flat `[n_states * G]` prompt fission spectrum.
    #[inline]
    pub fn state_chi_p_mut(&mut self) -> &mut [f64] {
        &mut self.chi_p
    }

    /// Mutable flat `[n_states * delayed_groups * G]` delayed fission spectrum.
    #[inline]
    pub fn state_chi_d_mut(&mut self) -> &mut [f64] {
        &mut self.chi_d
    }

    /// Mutable flat `[n_states * delayed_groups]` effective delayed fractions.
    #[inline]
    pub fn state_beta_i_mut(&mut self) -> &mut [f64] {
        &mut self.beta_i
    }

    /// Mutable flat `[n_states * G]` inverse neutron speeds.
    #[inline]
    pub fn state_inv_vel_mut(&mut self) -> &mut [f64] {
        &mut self.inv_vel
    }

    /// Mutable per-state isotropic `P0` scattering CSR matrices (`len == n_states`).
    #[inline]
    pub fn state_sig_s0_mut(&mut self) -> &mut [Arc<CsrMatrixF64>] {
        &mut self.sig_s0_states
    }

    /// Appends one unique [`MacroXsState`] to the state table without adding any cells,
    /// returning its assigned `u32` state index.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `state` array lengths mismatch `(n_groups, delayed_groups)`
    /// or `n_states()` exceeds `u32::MAX`.
    pub fn push_state(&mut self, state: &MacroXsState) -> Result<u32, DataError> {
        let ng = self.n_groups;
        let idel = self.delayed_groups;
        let idg = idel * ng;
        if state.sig_t.len() != ng
            || state.sig_tr.len() != ng
            || state.sig_t2.len() != ng
            || state.d0.len() != ng
            || state.d2.len() != ng
            || state.sig_a.len() != ng
            || state.nu_sig_f.len() != ng
            || state.kappa_prompt_sig_f.len() != ng
            || state.kappa_decay_sig_f.len() != ng
            || state.chi.len() != ng
            || state.chi_p.len() != ng
            || state.chi_d.len() != idg
            || state.beta_i.len() != idel
            || state.inv_vel.len() != ng
        {
            return Err(DataError::InvalidInput(format!(
                "push_state array length mismatch for G={ng}, I={idel}"
            )));
        }
        let s_idx = usize_to_u32(self.sig_s0_states.len())?;
        self.sig_t.extend_from_slice(&state.sig_t);
        self.sig_tr.extend_from_slice(&state.sig_tr);
        self.sig_t2.extend_from_slice(&state.sig_t2);
        self.d0.extend_from_slice(&state.d0);
        self.d2.extend_from_slice(&state.d2);
        self.sig_a.extend_from_slice(&state.sig_a);
        self.nu_sig_f.extend_from_slice(&state.nu_sig_f);
        self.kappa_prompt_sig_f
            .extend_from_slice(&state.kappa_prompt_sig_f);
        self.kappa_decay_sig_f
            .extend_from_slice(&state.kappa_decay_sig_f);
        self.chi.extend_from_slice(&state.chi);
        self.chi_p.extend_from_slice(&state.chi_p);
        self.chi_d.extend_from_slice(&state.chi_d);
        self.beta_i.extend_from_slice(&state.beta_i);
        self.inv_vel.extend_from_slice(&state.inv_vel);
        self.sig_s0_states.push(Arc::clone(&state.sig_s0));
        Ok(s_idx)
    }

    /// Appends one cell pointing to existing state `state_idx` (`< n_states()`).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `state_idx >= n_states()`.
    pub fn push_cell_state(&mut self, state_idx: u32) -> Result<(), DataError> {
        if u32_to_usize(state_idx) >= self.sig_s0_states.len() {
            return Err(DataError::InvalidInput(format!(
                "push_cell_state index {state_idx} >= n_states {}",
                self.sig_s0_states.len()
            )));
        }
        self.cell_to_state.push(state_idx);
        self.n_cells = self.cell_to_state.len();
        Ok(())
    }

    /// Appends a new unique state and appends one cell pointing to it, returning its state index.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `state` array lengths mismatch.
    pub fn push_state_and_cell(
        &mut self,
        state: &MacroXsState,
    ) -> Result<u32, DataError> {
        let s_idx = self.push_state(state)?;
        self.cell_to_state.push(s_idx);
        self.n_cells = self.cell_to_state.len();
        Ok(s_idx)
    }

    /// Appends all states and cells of `other` onto `self`, offsetting `other`'s state indices.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if `(n_groups, delayed_groups)` differ or total
    /// states overflow `u32`.
    pub fn append_field(&mut self, other: &Self) -> Result<(), DataError> {
        if self.n_groups != other.n_groups || self.delayed_groups != other.delayed_groups
        {
            return Err(DataError::InvalidInput(
                "append_field group/delayed_groups mismatch".to_string(),
            ));
        }
        let base_u32 = usize_to_u32(self.sig_s0_states.len())?;
        let new_total = self
            .sig_s0_states
            .len()
            .checked_add(other.sig_s0_states.len())
            .ok_or_else(|| {
                DataError::InvalidInput("append_field state count overflow".to_string())
            })?;
        let _ = usize_to_u32(new_total)?;

        self.sig_t.extend_from_slice(&other.sig_t);
        self.sig_tr.extend_from_slice(&other.sig_tr);
        self.sig_t2.extend_from_slice(&other.sig_t2);
        self.d0.extend_from_slice(&other.d0);
        self.d2.extend_from_slice(&other.d2);
        self.sig_a.extend_from_slice(&other.sig_a);
        self.nu_sig_f.extend_from_slice(&other.nu_sig_f);
        self.kappa_prompt_sig_f
            .extend_from_slice(&other.kappa_prompt_sig_f);
        self.kappa_decay_sig_f
            .extend_from_slice(&other.kappa_decay_sig_f);
        self.chi.extend_from_slice(&other.chi);
        self.chi_p.extend_from_slice(&other.chi_p);
        self.chi_d.extend_from_slice(&other.chi_d);
        self.beta_i.extend_from_slice(&other.beta_i);
        self.inv_vel.extend_from_slice(&other.inv_vel);
        self.sig_s0_states
            .extend(other.sig_s0_states.iter().cloned());
        self.cell_to_state
            .extend(other.cell_to_state.iter().map(|&s| base_u32 + s));
        self.n_cells = self.cell_to_state.len();
        Ok(())
    }

    /// Extracts state `state_idx` as an owned [`MacroXsState`].
    #[must_use]
    pub fn extract_state(&self, state_idx: usize) -> MacroXsState {
        let ng = self.n_groups;
        let idel = self.delayed_groups;
        let g0 = state_idx * ng;
        let d0 = state_idx * idel;
        let dg0 = state_idx * idel * ng;
        MacroXsState {
            sig_t: self.sig_t[g0..g0 + ng].to_vec(),
            sig_tr: self.sig_tr[g0..g0 + ng].to_vec(),
            sig_t2: self.sig_t2[g0..g0 + ng].to_vec(),
            d0: self.d0[g0..g0 + ng].to_vec(),
            d2: self.d2[g0..g0 + ng].to_vec(),
            sig_a: self.sig_a[g0..g0 + ng].to_vec(),
            nu_sig_f: self.nu_sig_f[g0..g0 + ng].to_vec(),
            kappa_prompt_sig_f: self.kappa_prompt_sig_f[g0..g0 + ng].to_vec(),
            kappa_decay_sig_f: self.kappa_decay_sig_f[g0..g0 + ng].to_vec(),
            chi: self.chi[g0..g0 + ng].to_vec(),
            chi_p: self.chi_p[g0..g0 + ng].to_vec(),
            chi_d: self.chi_d[dg0..dg0 + idel * ng].to_vec(),
            beta_i: self.beta_i[d0..d0 + idel].to_vec(),
            inv_vel: self.inv_vel[g0..g0 + ng].to_vec(),
            sig_s0: Arc::clone(&self.sig_s0_states[state_idx]),
        }
    }

    /// Consumes `self` into `(cell_to_state, MacroXsArrays)` with zero copies.
    #[must_use]
    pub fn into_arrays(self) -> (Vec<u32>, MacroXsArrays) {
        (
            self.cell_to_state,
            MacroXsArrays {
                sig_t: self.sig_t,
                sig_tr: self.sig_tr,
                sig_t2: self.sig_t2,
                d0: self.d0,
                d2: self.d2,
                sig_a: self.sig_a,
                nu_sig_f: self.nu_sig_f,
                kappa_prompt_sig_f: self.kappa_prompt_sig_f,
                kappa_decay_sig_f: self.kappa_decay_sig_f,
                chi: self.chi,
                chi_p: self.chi_p,
                chi_d: self.chi_d,
                beta_i: self.beta_i,
                inv_vel: self.inv_vel,
                sig_s0: self.sig_s0_states,
            },
        )
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_indexed_macro_xs_slashes_spx_ram_and_preserves_exact_accessors() {
        let ng = 33_usize;
        let idel = 8_usize;
        let n_regions = 10_usize;
        let n_cells = 330_840_usize; // SPX 919 * Tri(2)=24 * 15 axial layers

        let mut states = Vec::with_capacity(n_regions);
        for r in 0..n_regions {
            let mut st = MacroXsState::zeros(ng, idel);
            let rf = f64::from(u32::try_from(r + 1).expect("region fits u32"));
            for g in 0..ng {
                let gf = f64::from(u32::try_from(g + 1).expect("group fits u32"));
                st.sig_t[g] = 0.1 * rf + 0.001 * gf;
                st.sig_tr[g] = 0.09 * rf + 0.001 * gf;
                st.sig_t2[g] = st.sig_t[g];
                st.d0[g] = 1.0 / (3.0 * st.sig_tr[g]);
                st.d2[g] = 9.0 / (35.0 * st.sig_t2[g]);
                st.sig_a[g] = 0.02 * rf;
                st.nu_sig_f[g] = 0.03 * rf;
                st.kappa_prompt_sig_f[g] = 1.0e-12 * rf;
                st.kappa_decay_sig_f[g] = 1.0e-13 * rf;
                st.chi[g] = 1.0 / 33.0;
                st.chi_p[g] = 1.0 / 33.0;
                st.inv_vel[g] = 1.0e-8 * gf;
                for d in 0..idel {
                    st.chi_d[d * ng + g] = 1.0 / 33.0;
                }
            }
            st.beta_i.fill(0.0005 * rf);
            states.push(st);
        }

        let cell_to_state: Vec<u32> = (0..n_cells)
            .map(|c| u32::try_from(c % n_regions).expect("state fits u32"))
            .collect();
        let field = MacroXsField::from_states(cell_to_state, ng, idel, &states)
            .expect("from_states");
        assert_eq!(field.n_cells, n_cells);
        assert_eq!(field.n_states(), n_regions);
        // Dense cell-expanded SPX 33G would require ~1.77 GiB; state-indexed uses ~1.38 MiB.
        assert!(
            field.estimated_heap_bytes() < 2 * 1024 * 1024,
            "expected < 2 MiB, got {} B",
            field.estimated_heap_bytes()
        );
        for c in [0_usize, 7, 9, 123_456, n_cells - 1] {
            let r = c % n_regions;
            assert_eq!(field.state_of_cell(c), r);
            assert!((field.sig_t(c, 5) - states[r].sig_t[5]).abs() < 1.0e-15);
            assert!(
                (field.chi_d(c, 3, 12) - states[r].chi_d[3 * ng + 12]).abs() < 1.0e-15
            );
            assert!((field.beta_i(c, 7) - states[r].beta_i[7]).abs() < 1.0e-15);
            assert_eq!(field.cell_d0(c), states[r].d0.as_slice());
        }

        // Out-of-range cell_to_state entry must be rejected.
        assert!(MacroXsField::from_states(vec![10_u32], ng, idel, &states).is_err());
    }
}
