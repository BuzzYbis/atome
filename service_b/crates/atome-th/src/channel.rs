// SPDX-License-Identifier: MIT

//! 1D conservative liquid-sodium axial enthalpy FVM, momentum pressure drop,
//! and common-plenum flow-split closure (`ATOME-SPEC-01` Sec. 5.3 & `ATOME-SPEC-02` Sec. 5.2).
//!
//! Solves upward or reversed axial enthalpy via damped Newton–`TDMA` with optional Schur-complement
//! Robin wall coupling, evaluates Cheng–Todreas friction + gravity + orifice + acceleration +
//! transient inertia pressure drops via hoisted `ChannelDpCache`, and enforces equal-`Delta P`
//! common-plenum flow splits with deterministic canonical reduction order.

use crate::CoolantEos;
use crate::ThError;
use crate::eos::SodiumFinkLeibowitz;
use crate::materials::BundleGeometry;
use atome_data::{JPerKg, Kelvin, KgPerS, Pascal};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::channel::{
    UpwindSource, check_boiling_alarm_f64, select_upwind_source,
};
use atome_kernel::closures::{ct_coeffs_f64, ct_regime_bounds_f64, ct_turb_re_exp_f64};
use atome_kernel::tdma::solve_tdma_f64;
use rayon::prelude::*;

// - constants section                                                                - //

/// Minimum channel count for channel-parallel Rayon regions. Below it, fork-join latency and
/// worker wake-ups cost more than the per-channel work (M6 transient fixture: 4 channels ran
/// faster single-threaded; the 20-channel TH demo runs ~2.7x faster in parallel).
pub(crate) const PAR_MIN_CHANNELS: usize = 8;
/// Standard gravitational acceleration `[m/s^2]`.
pub const GRAVITY_G0: f64 = 9.80665;

// - structures section                                                               - //

/// Hydraulic loss and boiling alarm configuration for one axial subassembly channel.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelHydraulics {
    /// Hydraulic pin-bundle cross-sectional geometry.
    pub bundle: BundleGeometry,
    /// Axial finite-volume heights `Delta z_j` `[m]` (`j = 0..n_z`, bottom to top).
    pub dz_m: Vec<f64>,
    /// Spacer/grid form-loss coefficients `K_{grid,j}` per axial cell (`0.0` for wire-wrapped bundles).
    pub k_grid: Vec<f64>,
    /// Inlet gag/orifice loss coefficient `K_{orif,c}` applied ONCE at inlet (`ATOME-SPEC-02` Eq. 5.4).
    pub k_orif_inlet: f64,
    /// Minimum subcooling margin `Delta T_margin` `[K]` before triggering `BoilingAlarm` (default `10 K`).
    pub boiling_margin_k: f64,
    /// Multiplier on the Cheng–Todreas bundle friction factor (the M8c BEPU closure uncertainty;
    /// `1.0` nominal, which leaves every result bit-identical).
    pub friction_scale: f64,
}

impl ChannelHydraulics {
    // constructors
    /// Constructs channel hydraulics with validated uniform or zoned axial heights.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `dz_m`, `k_grid`, `k_orif_inlet`, or `boiling_margin_k` is invalid.
    pub fn try_new(
        bundle: BundleGeometry,
        dz_m: Vec<f64>,
        k_orif_inlet: f64,
        k_grid: Option<Vec<f64>>,
        boiling_margin_k: f64,
    ) -> Result<Self, ThError> {
        if dz_m.is_empty() || dz_m.iter().any(|&dz| !dz.is_finite() || dz <= 0.0) {
            return Err(ThError::InvalidInput(
                "channel dz_m must be non-empty with all finite values > 0".to_string(),
            ));
        }
        let n_z = dz_m.len();
        let k_grid_vec = match k_grid {
            Some(kg) => {
                if kg.len() != n_z || kg.iter().any(|&v| !v.is_finite() || v < 0.0) {
                    return Err(ThError::InvalidInput(
                        "k_grid length mismatch or negative/non-finite entry".to_string(),
                    ));
                }
                kg
            }
            None => vec![0.0; n_z],
        };
        if !k_orif_inlet.is_finite()
            || k_orif_inlet < 0.0
            || !boiling_margin_k.is_finite()
            || boiling_margin_k < 0.0
        {
            return Err(ThError::InvalidInput(
                "k_orif_inlet and boiling_margin_k must be finite and >= 0".to_string(),
            ));
        }
        Ok(Self {
            bundle,
            dz_m,
            k_grid: k_grid_vec,
            k_orif_inlet,
            boiling_margin_k,
            friction_scale: 1.0,
        })
    }

    // functions
    /// Number of axial fluid nodes `N_z`.
    #[must_use]
    pub fn n_axial(&self) -> usize {
        self.dz_m.len()
    }
}

/// Converged state of a single 1D axial sodium channel (`j = 0..n_z`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelEnergySolution {
    /// Axial sodium specific enthalpy profile `h_Na` `[J/kg]`.
    pub h_na: Vec<f64>,
    /// Axial sodium bulk temperature profile `T_Na` `[K]`.
    pub t_na: Vec<f64>,
    /// Axial sodium mass density profile `rho_Na` `[kg/m^3]`.
    pub rho_na: Vec<f64>,
    /// Axial sodium thermal conductivity profile `k_Na` `[W/(m*K)]`.
    pub k_na: Vec<f64>,
    /// Axial sodium dynamic viscosity profile `mu_Na` `[Pa*s]`.
    pub mu_na: Vec<f64>,
    /// Axial sodium isobaric heat capacity profile `c_p,Na` `[J/(kg*K)]`.
    pub cp_na: Vec<f64>,
    /// Enthalpy at bottom end `z = 0` (`h_in` for upward flow, `h[0]` for reversed flow).
    pub h_in_ch: f64,
    /// Enthalpy at top end `z = H_tot` (`h[n_z - 1]` for upward flow, `h_top_in` for reversed flow).
    pub h_out_ch: f64,
}

/// Reusable thread-local scratch for [`solve_channel_enthalpy_impl`] eliminating per-channel
/// per-iteration heap allocations for TDMA work arrays and axial diffusion coefficients.
#[derive(Default)]
struct ChannelEnthalpyScratch {
    q_net_w: Vec<f64>,
    d_ax: Vec<f64>,
    rhs: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    dh: Vec<f64>,
    cp_ws: Vec<f64>,
    dp_ws: Vec<f64>,
}

impl ChannelEnthalpyScratch {
    /// Resizes scratch slices to `n_z` (reusing existing capacity across calls).
    fn prepare(&mut self, n_z: usize) {
        self.q_net_w.clear();
        if self.q_net_w.capacity() < n_z {
            self.q_net_w.reserve(n_z - self.q_net_w.len());
        }
        self.d_ax.resize(n_z.saturating_sub(1), 0.0);
        self.rhs.resize(n_z, 0.0);
        self.a.resize(n_z, 0.0);
        self.b.resize(n_z, 0.0);
        self.c.resize(n_z, 0.0);
        self.dh.resize(n_z, 0.0);
        self.cp_ws.resize(n_z, 0.0);
        self.dp_ws.resize(n_z, 0.0);
    }
}

thread_local! {
    static CHANNEL_ENTH_SCRATCH: std::cell::RefCell<ChannelEnthalpyScratch> =
        std::cell::RefCell::new(ChannelEnthalpyScratch::default());
}

/// Scratch buffers holding axial liquid-sodium properties evaluated from `h_cur` (`len = n_z`).
struct ChannelThermoBuffers {
    temp: Vec<f64>,
    rho: Vec<f64>,
    k: Vec<f64>,
    mu: Vec<f64>,
    cp: Vec<f64>,
}

impl ChannelThermoBuffers {
    // constructors
    /// Allocates zero-initialized property buffers for `n_z` axial cells.
    fn new(n_z: usize) -> Self {
        Self {
            temp: vec![0.0_f64; n_z],
            rho: vec![0.0_f64; n_z],
            k: vec![0.0_f64; n_z],
            mu: vec![0.0_f64; n_z],
            cp: vec![0.0_f64; n_z],
        }
    }
}

/// Hoisted per-channel pressure-drop coefficients for fast repeated `Delta P(mdot)` and derivative evaluation.
struct ChannelDpCache<'a> {
    dz_m: &'a [f64],
    rho_na: &'a [f64],
    d_h_m: f64,
    inv_2a2: f64,
    re_bl: f64,
    re_bt: f64,
    c_fl: f64,
    c_ft: f64,
    inv_ln_re_ratio: f64,
    turb_exp: f64,
    grav_sum: f64,
    quad_coeff: f64,
    accel_coeff: f64,
    inertia: Option<(f64, f64)>,
    lam_fric_coeff: f64,
    turb_fric_coeff: f64,
    m_lam_max: f64,
    m_turb_min: f64,
    re_factor: Vec<f64>,
    re_factor_pow: Vec<f64>,
    lam_node: Vec<f64>,
    turb_node: Vec<f64>,
}

impl<'a> ChannelDpCache<'a> {
    // constructors
    /// Precomputes axial gravity, orifice/grid, acceleration, inertia, and Cheng–Todreas regime bounds.
    fn try_new(
        hyd: &'a ChannelHydraulics,
        eos: SodiumFinkLeibowitz,
        mdot_prev_dt: Option<(f64, f64)>,
        profiles: (&[f64], &'a [f64], &[f64]),
        t_in_k: f64,
        p_out_pa: f64,
    ) -> Result<Self, ThError> {
        let (t_na_k, rho_na, mu_na) = profiles;
        let n_z = hyd.n_axial();
        if t_na_k.len() != n_z || rho_na.len() != n_z || mu_na.len() != n_z {
            return Err(ThError::InvalidInput(
                "channel pressure profile lengths mismatch n_z".to_string(),
            ));
        }
        if !p_out_pa.is_finite() || p_out_pa <= 0.0 || !t_in_k.is_finite() {
            return Err(ThError::InvalidInput(
                "invalid outlet pressure or inlet temperature".to_string(),
            ));
        }
        let rho_in = eos.density(Kelvin::new(t_in_k), Pascal::new(p_out_pa))?;
        let (re_bl, re_bt) = ct_regime_bounds_f64(hyd.bundle.p_over_d)?;
        let (c_fl, c_ft) = ct_coeffs_f64(hyd.bundle.p_over_d, hyd.bundle.hw_over_d)?;
        let (c_fl, c_ft) = (c_fl * hyd.friction_scale, c_ft * hyd.friction_scale);
        let turb_exp = ct_turb_re_exp_f64();
        let inv_ln_re_ratio = 1.0 / (re_bt / re_bl).ln();

        let a_c = hyd.bundle.a_flow_m2;
        let d_h_m = hyd.bundle.d_h_m;
        let inv_2a2 = 0.5 / (a_c * a_c);

        let mut grav_sum = 0.0_f64;
        let mut grid_sum = 0.0_f64;
        let mut dz_sum = 0.0_f64;
        let mut lam_fric_coeff = 0.0_f64;
        let mut turb_fric_coeff = 0.0_f64;
        let mut m_lam_max = f64::INFINITY;
        let mut m_turb_min = 0.0_f64;

        let mut re_factor = Vec::with_capacity(n_z);
        let mut re_factor_pow = Vec::with_capacity(n_z);
        let mut lam_node = Vec::with_capacity(n_z);
        let mut turb_node = Vec::with_capacity(n_z);

        for j in 0..n_z {
            let dz_j = hyd.dz_m[j];
            let rho_j = rho_na[j];
            let mu_j = mu_na[j];
            if !rho_j.is_finite() || rho_j <= 0.0 || !mu_j.is_finite() || mu_j <= 0.0 {
                return Err(ThError::InvalidInput(
                    "channel rho_na and mu_na must be finite and > 0".to_string(),
                ));
            }
            grav_sum += rho_j * GRAVITY_G0 * dz_j;
            grid_sum += hyd.k_grid[j] / rho_j;
            dz_sum += dz_j;

            let rf = d_h_m / (a_c * mu_j);
            let rf_pow = rf.powf(turb_exp);
            let lam_j = (c_fl * mu_j * dz_j) / (2.0 * rho_j * a_c * d_h_m * d_h_m);
            let turb_j = (c_ft * dz_j * inv_2a2) / (d_h_m * rho_j * rf_pow);
            lam_fric_coeff += lam_j;
            turb_fric_coeff += turb_j;
            m_lam_max = m_lam_max.min(re_bl / rf);
            m_turb_min = m_turb_min.max(re_bt / rf);

            re_factor.push(rf);
            re_factor_pow.push(rf_pow);
            lam_node.push(lam_j);
            turb_node.push(turb_j);
        }

        let quad_coeff = (grid_sum + hyd.k_orif_inlet / rho_in) * inv_2a2;
        let accel_coeff = (1.0 / rho_na[n_z - 1] - 1.0 / rho_in) / (a_c * a_c);
        let inertia = match mdot_prev_dt {
            Some((m_old, dt_s)) => {
                if !m_old.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
                    return Err(ThError::InvalidInput(
                        "invalid previous flow rate or time step for channel inertia"
                            .to_string(),
                    ));
                }
                Some((dz_sum / (a_c * dt_s), m_old))
            }
            None => None,
        };

        Ok(Self {
            dz_m: &hyd.dz_m,
            rho_na,
            d_h_m,
            inv_2a2,
            re_bl,
            re_bt,
            c_fl,
            c_ft,
            inv_ln_re_ratio,
            turb_exp,
            grav_sum,
            quad_coeff,
            accel_coeff,
            inertia,
            lam_fric_coeff,
            turb_fric_coeff,
            m_lam_max,
            m_turb_min,
            re_factor,
            re_factor_pow,
            lam_node,
            turb_node,
        })
    }

    // functions
    /// Evaluates total channel pressure drop `Delta P(m)` `[Pa]` using folded laminar/turbulent fast paths.
    fn eval_dp(&self, m: f64) -> Result<f64, ThError> {
        let m_abs = m.abs();
        let inertia_dp = match self.inertia {
            Some((slope, m_old)) => slope * (m - m_old),
            None => 0.0,
        };
        let base = self.grav_sum
            + inertia_dp
            + self.quad_coeff * m * m_abs
            + self.accel_coeff * m * m;
        // Fast-path globally pure laminar or turbulent flow with pre-summed coefficients;
        // fall back to per-node blending only inside the Cheng–Todreas transition band.
        let fric = if m_abs <= self.m_lam_max {
            self.lam_fric_coeff * m
        } else if m_abs >= self.m_turb_min {
            self.turb_fric_coeff * m * m_abs.powf(1.0 - self.turb_exp)
        } else {
            let m_pow_e = m_abs.powf(self.turb_exp);
            let m_pow_1me = m_abs / m_pow_e;
            let dyn_num = m * m_abs * self.inv_2a2;
            let mut sum = 0.0_f64;
            for j in 0..self.dz_m.len() {
                let re_b = m_abs * self.re_factor[j];
                if re_b <= self.re_bl {
                    sum += self.lam_node[j] * m;
                } else if re_b >= self.re_bt {
                    sum += self.turb_node[j] * m * m_pow_1me;
                } else {
                    let psi_b = (re_b / self.re_bl).ln() * self.inv_ln_re_ratio;
                    let f_lam = self.c_fl / re_b;
                    let f_turb = self.c_ft / (m_pow_e * self.re_factor_pow[j]);
                    let f_b = f_lam * (1.0 - psi_b).cbrt() + f_turb * psi_b.cbrt();
                    sum += (f_b * self.dz_m[j] / self.d_h_m) * (dyn_num / self.rho_na[j]);
                }
            }
            sum
        };
        let dp = base + fric;
        if !dp.is_finite() {
            return Err(ThError::NonConverged(
                "channel pressure drop evaluated to non-finite value".to_string(),
            ));
        }
        Ok(dp)
    }

    /// Evaluates `(Delta P(m), d(Delta P)/dm)` `[Pa, Pa*s/kg]`, using central differences inside the transition band.
    fn eval_dp_and_deriv(&self, m: f64) -> Result<(f64, f64), ThError> {
        let m_abs = m.abs();
        let (inertia_dp, inertia_slope) = match self.inertia {
            Some((slope, m_old)) => (slope * (m - m_old), slope),
            None => (0.0, 0.0),
        };
        let dbase_dm =
            inertia_slope + 2.0 * self.quad_coeff * m_abs + 2.0 * self.accel_coeff * m;
        if m_abs <= self.m_lam_max {
            let base = self.grav_sum
                + inertia_dp
                + self.quad_coeff * m * m_abs
                + self.accel_coeff * m * m;
            let dp = base + self.lam_fric_coeff * m;
            if !dp.is_finite() {
                return Err(ThError::NonConverged(
                    "channel laminar pressure drop non-finite".to_string(),
                ));
            }
            return Ok((dp, dbase_dm + self.lam_fric_coeff));
        }
        if m_abs >= self.m_turb_min {
            let m_pow = m_abs.powf(1.0 - self.turb_exp);
            let base = self.grav_sum
                + inertia_dp
                + self.quad_coeff * m * m_abs
                + self.accel_coeff * m * m;
            let dp = base + self.turb_fric_coeff * m * m_pow;
            if !dp.is_finite() {
                return Err(ThError::NonConverged(
                    "channel turbulent pressure drop non-finite".to_string(),
                ));
            }
            let dfric_dm = (2.0 - self.turb_exp) * self.turb_fric_coeff * m_pow;
            return Ok((dp, dbase_dm + dfric_dm));
        }
        let dp = self.eval_dp(m)?;
        let eps = 1.0e-6 * m_abs.max(1.0);
        let ddp_dm = (self.eval_dp(m + eps)? - self.eval_dp(m - eps)?) / (2.0 * eps);
        Ok((dp, ddp_dm))
    }
}

// - enumerations section                                                             - //

/// Flow-split mode across core subassembly channels (`ATOME-SPEC-02` Sec. 5.2).
#[derive(Clone, Debug, PartialEq)]
pub enum FlowSplitMode {
    /// Solve common core plenum pressure drop `Delta P_core` so `sum_c mdot_c(Delta P_core) == mdot_core`.
    CommonPlenum,
    /// Fixed orifice-zone flow fractions summing to 1.0 (computes `Delta P_c` per channel without re-splitting).
    PrescribedFractions(Vec<f64>),
}

// - functions section                                                                - //

/// Maps `f` over channels `0..n_ch` in canonical order, in parallel only when `n_ch` reaches
/// [`PAR_MIN_CHANNELS`]. The collected results are identical either way.
pub(crate) fn map_channels<T, F>(n_ch: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if n_ch >= PAR_MIN_CHANNELS {
        (0..n_ch).into_par_iter().map(f).collect()
    } else {
        (0..n_ch).map(f).collect()
    }
}

/// Evaluates `T`, `rho`, `k`, `mu`, and `c_p` at every axial cell from specific enthalpy `h_cur` `[J/kg]`.
fn eval_channel_thermo_state(
    eos: SodiumFinkLeibowitz,
    p_ref: Pascal,
    h_cur: &[f64],
    st: &mut ChannelThermoBuffers,
) -> Result<(), ThError> {
    for (j, &h_j) in h_cur.iter().enumerate() {
        let t_k = eos.temp_from_hp(JPerKg::new(h_j), p_ref)?;
        st.temp[j] = t_k.get();
        st.rho[j] = eos.density(t_k, p_ref)?;
        st.k[j] = eos.thermal_conductivity(t_k, p_ref)?;
        st.mu[j] = eos.viscosity(t_k, p_ref)?;
        st.cp[j] = eos.specific_heat(t_k)?;
    }
    Ok(())
}

/// Validates slice lengths, finiteness, pressure sign, non-zero steady flow, and optional `transient_prev`.
fn validate_channel_enthalpy_inputs(
    n_z: usize,
    mdot_kg_s: f64,
    t_in_k: f64,
    p_ref_pa: f64,
    q_wall_w: &[f64],
    q_iwf_w: &[f64],
    transient_prev: Option<(&[f64], f64)>,
) -> Result<(), ThError> {
    if q_wall_w.len() != n_z
        || q_iwf_w.len() != n_z
        || q_wall_w.iter().any(|v| !v.is_finite())
        || q_iwf_w.iter().any(|v| !v.is_finite())
        || !mdot_kg_s.is_finite()
        || !t_in_k.is_finite()
        || !p_ref_pa.is_finite()
        || p_ref_pa <= 0.0
        || (transient_prev.is_none() && mdot_kg_s == 0.0)
    {
        return Err(ThError::InvalidInput(
            "invalid channel enthalpy inputs, zero steady mass flow, or profile mismatch"
                .to_string(),
        ));
    }
    if let Some((h_prev, dt_s)) = transient_prev
        && (h_prev.len() != n_z
            || h_prev.iter().any(|v| !v.is_finite())
            || !dt_s.is_finite()
            || dt_s <= 0.0)
    {
        return Err(ThError::InvalidInput(
            "invalid transient_prev h_prev or dt_s".to_string(),
        ));
    }
    Ok(())
}

/// Assembles the axial enthalpy FVM residual `rhs = -R` and tridiagonal Newton Jacobian `(a, b, c)`,
/// returning `max_j |R_j|` `[W]`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal Newton residual and tridiagonal Jacobian workspace helper"
)]
fn assemble_channel_enthalpy_system(
    hyd: &ChannelHydraulics,
    h_cur: &[f64],
    t_cur: &[f64],
    rho_cur: &[f64],
    k_cur: &[f64],
    cp_cur: &[f64],
    q_net_w: &[f64],
    h_plenum_in: f64,
    mdot_kg_s: f64,
    transient_prev: Option<(&[f64], f64)>,
    robin_wall: Option<(&[f64], &[f64])>,
    d_ax: &mut [f64],
    rhs: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    c: &mut [f64],
) -> f64 {
    let n_z = hyd.n_axial();
    let a_c = hyd.bundle.a_flow_m2;
    let forward = mdot_kg_s >= 0.0;
    let abs_mdot = mdot_kg_s.abs();

    for j in 0..n_z.saturating_sub(1) {
        let denom = k_cur[j] * hyd.dz_m[j + 1] + k_cur[j + 1] * hyd.dz_m[j];
        d_ax[j] = a_c * (2.0 * k_cur[j] * k_cur[j + 1]) / denom;
    }

    let mut max_res = 0.0_f64;
    for j in 0..n_z {
        let cap_rate = match transient_prev {
            Some((h_prev, dt_s)) => {
                rho_cur[j] * a_c * hyd.dz_m[j] * ((h_cur[j] - h_prev[j]) / dt_s)
            }
            None => 0.0,
        };
        let h_up = match select_upwind_source(j, n_z, forward) {
            UpwindSource::Inlet | UpwindSource::Outlet => h_plenum_in,
            UpwindSource::Cell(idx) => h_cur[idx],
        };
        let adv = abs_mdot * (h_cur[j] - h_up);
        let cond_top = if j + 1 < n_z {
            d_ax[j] * (t_cur[j + 1] - t_cur[j])
        } else {
            0.0
        };
        let cond_bot = if j > 0 {
            d_ax[j - 1] * (t_cur[j] - t_cur[j - 1])
        } else {
            0.0
        };
        let (robin_res, robin_diag) = match robin_wall {
            Some((t_ref, u_wall)) => {
                (u_wall[j] * (t_cur[j] - t_ref[j]), u_wall[j] / cp_cur[j])
            }
            None => (0.0, 0.0),
        };
        // Residual of eq:na-fvm: R_j = storage + adv - cond_top + cond_bot - q_net + robin_res = 0.
        let r_j = cap_rate + adv - cond_top + cond_bot - q_net_w[j] + robin_res;
        rhs[j] = -r_j;
        max_res = max_res.max(r_j.abs());

        let cap_diag = match transient_prev {
            Some((_, dt_s)) => rho_cur[j] * a_c * hyd.dz_m[j] / dt_s,
            None => 0.0,
        };
        let d_bot = if j > 0 { d_ax[j - 1] } else { 0.0 };
        let d_top = if j + 1 < n_z { d_ax[j] } else { 0.0 };
        a[j] = if j > 0 {
            -(if forward { abs_mdot } else { 0.0 }) - d_bot / cp_cur[j - 1]
        } else {
            0.0
        };
        c[j] = if j + 1 < n_z {
            -(if forward { 0.0 } else { abs_mdot }) - d_top / cp_cur[j + 1]
        } else {
            0.0
        };
        b[j] = cap_diag + abs_mdot + (d_bot + d_top) / cp_cur[j] + robin_diag;
    }
    max_res
}

/// Solves conservative axial enthalpy FVM (`ATOME-SPEC-02` Eq. 5.3) for steady state (`dt = None`)
/// or implicit backward-Euler step (`dt = Some(dt_s)` with `h_prev` and `rho_prev`).
///
/// External heat source into cell `j` is `q_wall_w[j] - q_iwf_w[j]` `[W]`, where
/// `q_wall_w[j] = P_h * dz_j * q''_w` and `q_iwf_w[j] = P_hex * dz_j * q''_iwf`.
/// For upward flow (`mdot_kg_s >= 0`), fluid enters at `z = 0` with enthalpy from `t_in_k`;
/// for reversed flow (`mdot_kg_s < 0`), fluid enters at `z = H_tot` with enthalpy from `t_in_k`.
///
/// # Errors
/// Returns `ThError::InvalidInput` for mismatched lengths or out-of-range states, or
/// `ThError::NonConverged` if the damped Newton enthalpy iteration fails to converge.
#[allow(
    clippy::too_many_arguments,
    reason = "channel enthalpy solver requires geometry, EOS, flow rate, boundary enthalpy, wall/IWF fluxes, and optional transient state"
)]
pub fn solve_channel_enthalpy(
    hyd: &ChannelHydraulics,
    eos: &SodiumFinkLeibowitz,
    mdot_kg_s: f64,
    t_in_k: f64,
    p_ref_pa: f64,
    q_wall_w: &[f64],
    q_iwf_w: &[f64],
    transient_prev: Option<(&[f64], f64)>,
    tol_rel: f64,
) -> Result<ChannelEnergySolution, ThError> {
    solve_channel_enthalpy_impl(
        hyd,
        *eos,
        mdot_kg_s,
        t_in_k,
        p_ref_pa,
        q_wall_w,
        q_iwf_w,
        transient_prev,
        None,
        tol_rel,
    )
}

/// Validates optional Robin wall linearization `(t_ref, u_wall)` lengths, finiteness, and `u_wall >= 0`.
fn validate_robin_wall(
    n_z: usize,
    robin_wall: Option<(&[f64], &[f64])>,
) -> Result<(), ThError> {
    if let Some((t_ref, u_wall)) = robin_wall
        && (t_ref.len() != n_z
            || u_wall.len() != n_z
            || t_ref.iter().any(|v| !v.is_finite())
            || u_wall.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(ThError::InvalidInput(
            "invalid robin_wall slice lengths or negative/non-finite wall conductance"
                .to_string(),
        ));
    }
    Ok(())
}

/// Internal enthalpy solver entry point adding Schur-complement Robin wall terms `(t_ref, u_wall)`.
#[allow(
    clippy::too_many_arguments,
    reason = "coupled Schur-complement transient enthalpy solver requires Robin wall linearization slices"
)]
pub(crate) fn solve_channel_enthalpy_robin(
    hyd: &ChannelHydraulics,
    eos: SodiumFinkLeibowitz,
    mdot_kg_s: f64,
    t_in_k: f64,
    p_ref_pa: f64,
    q_wall_w: &[f64],
    q_iwf_w: &[f64],
    transient_prev: Option<(&[f64], f64)>,
    robin_wall: Option<(&[f64], &[f64])>,
    tol_rel: f64,
) -> Result<ChannelEnergySolution, ThError> {
    solve_channel_enthalpy_impl(
        hyd,
        eos,
        mdot_kg_s,
        t_in_k,
        p_ref_pa,
        q_wall_w,
        q_iwf_w,
        transient_prev,
        robin_wall,
        tol_rel,
    )
}

/// Computes characteristic power scale `[W]` for Newton residual convergence and fills `q_net_w = q_wall - q_iwf`.
fn compute_enthalpy_scale_w(
    hyd: &ChannelHydraulics,
    abs_mdot: f64,
    q_wall_w: &[f64],
    q_iwf_w: &[f64],
    transient_prev: Option<(&[f64], f64)>,
    robin_wall: Option<(&[f64], &[f64])>,
    q_net_w: &mut Vec<f64>,
) -> f64 {
    let mut scale_w = abs_mdot * 1.0e5;
    for (j, (&qw, &qi)) in q_wall_w.iter().zip(q_iwf_w).enumerate() {
        let qn = qw - qi;
        q_net_w.push(qn);
        scale_w = scale_w.max(qn.abs());
        if let Some((t_ref, u_wall)) = robin_wall {
            scale_w = scale_w.max(0.5 * u_wall[j] * t_ref[j].abs());
        }
    }
    scale_w = scale_w.max(1.0);
    if let Some((h_prev, dt_s)) = transient_prev {
        let rho_ref = 860.0_f64;
        for (&dz, &hp) in hyd.dz_m.iter().zip(h_prev) {
            let storage_w =
                (rho_ref * hyd.bundle.a_flow_m2 * dz / dt_s) * hp.abs().max(1.0e5);
            scale_w = scale_w.max(storage_w);
        }
    }
    scale_w
}

/// Damped Newton–`TDMA` axial enthalpy solver backing [`solve_channel_enthalpy`] and [`solve_channel_enthalpy_robin`].
#[allow(
    clippy::too_many_arguments,
    reason = "internal channel enthalpy solver implementation with optional transient and Robin wall terms"
)]
fn solve_channel_enthalpy_impl(
    hyd: &ChannelHydraulics,
    eos: SodiumFinkLeibowitz,
    mdot_kg_s: f64,
    t_in_k: f64,
    p_ref_pa: f64,
    q_wall_w: &[f64],
    q_iwf_w: &[f64],
    transient_prev: Option<(&[f64], f64)>,
    robin_wall: Option<(&[f64], &[f64])>,
    tol_rel: f64,
) -> Result<ChannelEnergySolution, ThError> {
    let n_z = hyd.n_axial();
    validate_channel_enthalpy_inputs(
        n_z,
        mdot_kg_s,
        t_in_k,
        p_ref_pa,
        q_wall_w,
        q_iwf_w,
        transient_prev,
    )?;
    validate_robin_wall(n_z, robin_wall)?;

    let p_ref = Pascal::new(p_ref_pa);
    let h_plenum_in = eos.enthalpy_from_tp(Kelvin::new(t_in_k), p_ref)?.get();
    let forward = mdot_kg_s >= 0.0;
    let abs_mdot = mdot_kg_s.abs();

    let mut h_cur = match transient_prev {
        Some((h_prev, _)) => h_prev.to_vec(),
        None => vec![h_plenum_in; n_z],
    };
    let mut st = ChannelThermoBuffers::new(n_z);

    let converged =
        CHANNEL_ENTH_SCRATCH.with_borrow_mut(|ws| -> Result<bool, ThError> {
            ws.prepare(n_z);
            let scale_w = compute_enthalpy_scale_w(
                hyd,
                abs_mdot,
                q_wall_w,
                q_iwf_w,
                transient_prev,
                robin_wall,
                &mut ws.q_net_w,
            );
            let (h_lo_b, h_hi_b) = SodiumFinkLeibowitz::enthalpy_bounds();
            for _iter in 0..48 {
                eval_channel_thermo_state(eos, p_ref, &h_cur, &mut st)?;
                let max_res = assemble_channel_enthalpy_system(
                    hyd,
                    &h_cur,
                    &st.temp,
                    &st.rho,
                    &st.k,
                    &st.cp,
                    &ws.q_net_w,
                    h_plenum_in,
                    mdot_kg_s,
                    transient_prev,
                    robin_wall,
                    &mut ws.d_ax,
                    &mut ws.rhs,
                    &mut ws.a,
                    &mut ws.b,
                    &mut ws.c,
                );

                if max_res <= tol_rel * scale_w {
                    return Ok(true);
                }
                if n_z == 1 {
                    if ws.b[0].abs() <= 1.0e-30 {
                        return Err(ThError::NonConverged(
                            "1-node sodium channel Jacobian singular".to_string(),
                        ));
                    }
                    ws.dh[0] = ws.rhs[0] / ws.b[0];
                } else {
                    solve_tdma_f64(
                        &ws.a,
                        &ws.b,
                        &ws.c,
                        &ws.rhs,
                        &mut ws.dh,
                        &mut ws.cp_ws,
                        &mut ws.dp_ws,
                    )?;
                }

                // Damped step guard keeps iterates inside liquid sodium enthalpy domain [h(371 K), h(1644 K)].
                let mut alpha = 1.0_f64;
                for (&h_j, &dh_j) in h_cur.iter().zip(&ws.dh[..n_z]) {
                    let h_cand = h_j + alpha * dh_j;
                    if h_cand < h_lo_b.get() && dh_j < 0.0 {
                        alpha = alpha.min(0.5 * (h_lo_b.get() - h_j) / dh_j);
                    } else if h_cand > h_hi_b.get() && dh_j > 0.0 {
                        alpha = alpha.min(0.5 * (h_hi_b.get() - h_j) / dh_j);
                    }
                }
                let mut max_dh = 0.0_f64;
                for (h_j, &dh_j) in h_cur.iter_mut().zip(&ws.dh[..n_z]) {
                    let step_j = alpha * dh_j;
                    *h_j += step_j;
                    max_dh = max_dh.max(step_j.abs());
                }
                if max_dh <= tol_rel * 1.0e5 && max_res <= tol_rel * 10.0 * scale_w {
                    eval_channel_thermo_state(eos, p_ref, &h_cur, &mut st)?;
                    return Ok(true);
                }
            }
            Ok(false)
        })?;

    if !converged {
        return Err(ThError::NonConverged(
            "sodium channel enthalpy Newton did not converge".to_string(),
        ));
    }

    let (h_in_ch, h_out_ch) = if forward {
        (h_plenum_in, h_cur[n_z - 1])
    } else {
        (h_cur[0], h_plenum_in)
    };
    Ok(ChannelEnergySolution {
        h_na: h_cur,
        t_na: st.temp,
        rho_na: st.rho,
        k_na: st.k,
        mu_na: st.mu,
        cp_na: st.cp,
        h_in_ch,
        h_out_ch,
    })
}

/// Evaluates friction pressure drop coefficient using hoisted Cheng–Todreas bounds/coefficients.
#[allow(
    clippy::too_many_arguments,
    reason = "internal friction helper taking hoisted Cheng-Todreas geometry constants"
)]
fn friction_dp_pa_with_coeffs(
    bundle: &BundleGeometry,
    re_bl: f64,
    re_bt: f64,
    c_fl: f64,
    c_ft: f64,
    turb_exp: f64,
    mdot_kg_s: f64,
    rho_kg_m3: f64,
    mu_pa_s: f64,
    dz_m: f64,
) -> Result<f64, ThError> {
    if !rho_kg_m3.is_finite()
        || rho_kg_m3 <= 0.0
        || !mu_pa_s.is_finite()
        || mu_pa_s <= 0.0
    {
        return Err(ThError::InvalidInput(
            "sodium density and viscosity must be finite and > 0".to_string(),
        ));
    }
    let re_b = (mdot_kg_s.abs() * bundle.d_h_m) / (bundle.a_flow_m2 * mu_pa_s);
    if re_b <= re_bl {
        return Ok((dz_m / bundle.d_h_m)
            * (c_fl * mu_pa_s / (2.0 * rho_kg_m3 * bundle.a_flow_m2 * bundle.d_h_m))
            * mdot_kg_s);
    }
    let f_b = if re_b >= re_bt {
        c_ft / re_b.powf(turb_exp)
    } else {
        let psi_b = (re_b / re_bl).ln() / (re_bt / re_bl).ln();
        let f_lam = c_fl / re_b;
        let f_turb = c_ft / re_b.powf(turb_exp);
        f_lam * (1.0 - psi_b).cbrt() + f_turb * psi_b.cbrt()
    };
    if !f_b.is_finite() {
        return Err(ThError::NonConverged(
            "Cheng-Todreas friction factor non-finite".to_string(),
        ));
    }
    let dyn_p = mdot_kg_s * mdot_kg_s.abs()
        / (2.0 * rho_kg_m3 * bundle.a_flow_m2 * bundle.a_flow_m2);
    Ok((f_b * dz_m / bundle.d_h_m) * dyn_p)
}

/// Computes 1D axial pressure drop `Delta P_c(mdot_c)` (`ATOME-SPEC-02` Eq. 5.4), node pressures
/// `P_j` downward from `p_out_pa`, and validates boiling margin at every axial node.
///
/// # Errors
/// Returns `ThError::InvalidInput` for mismatched lengths or non-physical pressure/temperature,
/// or `ThError::BoilingAlarm` when `check_boiling` is enabled and subcooling drops below margin.
#[allow(
    clippy::too_many_arguments,
    reason = "pressure-drop closure requires channel hydraulics, EOS, flow history, state profiles, and outlet BC"
)]
pub fn channel_pressure_and_boiling(
    hyd: &ChannelHydraulics,
    eos: &SodiumFinkLeibowitz,
    mdot_kg_s: f64,
    mdot_prev_dt: Option<(f64, f64)>,
    t_na_k: &[f64],
    rho_na: &[f64],
    mu_na: &[f64],
    t_in_k: f64,
    p_out_pa: f64,
    check_boiling: bool,
) -> Result<(f64, Vec<f64>, Vec<Kelvin>), ThError> {
    let n_z = hyd.n_axial();
    if t_na_k.len() != n_z || rho_na.len() != n_z || mu_na.len() != n_z {
        return Err(ThError::InvalidInput(
            "channel pressure profile lengths mismatch n_z".to_string(),
        ));
    }
    if !p_out_pa.is_finite() || p_out_pa <= 0.0 || !t_in_k.is_finite() {
        return Err(ThError::InvalidInput(
            "invalid outlet pressure or inlet temperature".to_string(),
        ));
    }
    let p_ref = Pascal::new(p_out_pa);
    let rho_in = eos.density(Kelvin::new(t_in_k), p_ref)?;
    let (re_bl, re_bt) = ct_regime_bounds_f64(hyd.bundle.p_over_d)?;
    let (c_fl, c_ft) = ct_coeffs_f64(hyd.bundle.p_over_d, hyd.bundle.hw_over_d)?;
    let (c_fl, c_ft) = (c_fl * hyd.friction_scale, c_ft * hyd.friction_scale);
    let turb_exp = ct_turb_re_exp_f64();
    let a_c = hyd.bundle.a_flow_m2;

    let mut seg_dp = vec![0.0_f64; n_z];
    for j in 0..n_z {
        let inertia = match mdot_prev_dt {
            Some((mdot_old, dt_s)) => {
                (hyd.dz_m[j] / a_c) * ((mdot_kg_s - mdot_old) / dt_s)
            }
            None => 0.0,
        };
        let grav = rho_na[j] * GRAVITY_G0 * hyd.dz_m[j];
        let fric = friction_dp_pa_with_coeffs(
            &hyd.bundle,
            re_bl,
            re_bt,
            c_fl,
            c_ft,
            turb_exp,
            mdot_kg_s,
            rho_na[j],
            mu_na[j],
            hyd.dz_m[j],
        )?;
        let grid =
            hyd.k_grid[j] * (mdot_kg_s * mdot_kg_s.abs() / (2.0 * rho_na[j] * a_c * a_c));
        seg_dp[j] = inertia + grav + fric + grid;
    }

    // Inlet orifice applies ONCE outside axial sum (`ATOME-SPEC-02` Eq. 5.4).
    let orif_dp =
        hyd.k_orif_inlet * (mdot_kg_s * mdot_kg_s.abs() / (2.0 * rho_in * a_c * a_c));
    let rho_out = rho_na[n_z - 1];
    let accel_dp = (mdot_kg_s * mdot_kg_s / (a_c * a_c)) * (1.0 / rho_out - 1.0 / rho_in);

    let dp_total = seg_dp.iter().sum::<f64>() + orif_dp + accel_dp;

    // Reconstruct node center pressures top-down from outlet plenum P_out.
    let mut p_nodes = vec![0.0_f64; n_z];
    let mut p_above = p_out_pa;
    for j in (0..n_z).rev() {
        let p_j = p_above + 0.5 * seg_dp[j];
        if !p_j.is_finite() || p_j <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "non-positive local sodium pressure {p_j} Pa at node {j}"
            )));
        }
        p_nodes[j] = p_j;
        p_above += seg_dp[j];
    }

    let mut margins = Vec::with_capacity(n_z);
    for j in 0..n_z {
        let t_sat = eos.saturation_temp(Pascal::new(p_nodes[j]))?;
        if check_boiling {
            margins.push(check_boiling_alarm_f64(
                t_na_k[j],
                t_sat.get(),
                hyd.boiling_margin_k,
            )?);
        } else {
            margins.push(Kelvin::new(t_sat.get() - t_na_k[j]));
        }
    }

    Ok((dp_total, p_nodes, margins))
}

/// Inverts `Delta P(m) == dp_target` for one channel, returning `(mdot, d(mdot)/d(Delta P))`.
/// Uses damped Newton with a monotonic bracketed bisection fallback.
fn solve_channel_mdot_for_dp_cached(
    cache: &ChannelDpCache<'_>,
    dp_target: f64,
    mdot_init: f64,
) -> Result<(f64, f64), ThError> {
    let mut m = mdot_init;
    for _ in 0..48 {
        let (dp, ddp_dm) = cache.eval_dp_and_deriv(m)?;
        let f = dp - dp_target;
        let scale = m.abs().max(1.0);
        if f.abs() <= 1.0e-13 * dp_target.abs().max(1.0)
            && ddp_dm.is_finite()
            && ddp_dm > 1.0e-12
        {
            return Ok((m, 1.0 / ddp_dm));
        }
        if !ddp_dm.is_finite() || ddp_dm <= 1.0e-12 {
            break;
        }
        let step = (f / ddp_dm).clamp(-2.0 * scale, 2.0 * scale);
        m -= step;
        if step.abs() <= 1.0e-14 * scale {
            let (_, slope) = cache.eval_dp_and_deriv(m)?;
            return Ok((m, 1.0 / slope.max(1.0e-12)));
        }
    }

    // Fallback bracketed bisection on monotonic forced-flow curve.
    let mut lo = -20.0 * mdot_init.abs().max(50.0);
    let mut hi = 20.0 * mdot_init.abs().max(50.0);
    let mut f_lo = cache.eval_dp(lo)? - dp_target;
    if f_lo > 0.0 || (cache.eval_dp(hi)? - dp_target) < 0.0 {
        return Err(ThError::NonConverged(
            "unable to bracket channel mdot(Delta P_core)".to_string(),
        ));
    }
    for _ in 0..80 {
        let mid = f64::midpoint(lo, hi);
        let f_mid = cache.eval_dp(mid)? - dp_target;
        if f_mid.abs() <= 1.0e-11 * dp_target.abs().max(1.0)
            || (hi - lo) <= 1.0e-12 * mid.abs().max(1.0)
        {
            let (_, slope) = cache.eval_dp_and_deriv(mid)?;
            return Ok((mid, 1.0 / slope.max(1.0e-12)));
        }
        if (f_lo < 0.0 && f_mid < 0.0) || (f_lo > 0.0 && f_mid > 0.0) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    let mid = f64::midpoint(lo, hi);
    let (_, slope) = cache.eval_dp_and_deriv(mid)?;
    Ok((mid, 1.0 / slope.max(1.0e-12)))
}

/// Applies fixed orifice-zone flow fractions summing to `1.0` and returns `(max_dp, mdots)`.
#[allow(
    clippy::too_many_arguments,
    reason = "prescribed orifice-zone flow-split helper"
)]
fn solve_prescribed_flow_split(
    channels: &[&ChannelHydraulics],
    fracs: &[f64],
    eos: SodiumFinkLeibowitz,
    mdot_tot: f64,
    t_in: &[Kelvin],
    p_out: Pascal,
    t_na_profiles: &[&[f64]],
    rho_na_profiles: &[&[f64]],
    mu_na_profiles: &[&[f64]],
    mdot_prev_dt: Option<(&[KgPerS], f64)>,
) -> Result<(Pascal, Vec<KgPerS>), ThError> {
    let n_ch = channels.len();
    if fracs.len() != n_ch || fracs.iter().any(|&f| !f.is_finite() || f < 0.0) {
        return Err(ThError::InvalidInput(
            "PrescribedFractions invalid length or negative entry".to_string(),
        ));
    }
    let sum_f: f64 = fracs.iter().sum();
    if (sum_f - 1.0).abs() > 1.0e-9 {
        return Err(ThError::InvalidInput(format!(
            "PrescribedFractions sum {sum_f} != 1.0"
        )));
    }
    let mut mdot_out = Vec::with_capacity(n_ch);
    let mut max_dp = 0.0_f64;
    for c in 0..n_ch {
        let m_c = mdot_tot * fracs[c];
        let prev_c = mdot_prev_dt.map(|(v, dt)| (v[c].get(), dt));
        let cache = ChannelDpCache::try_new(
            channels[c],
            eos,
            prev_c,
            (t_na_profiles[c], rho_na_profiles[c], mu_na_profiles[c]),
            t_in[c].get(),
            p_out.get(),
        )?;
        let dp_c = cache.eval_dp(m_c)?;
        max_dp = max_dp.max(dp_c);
        mdot_out.push(KgPerS::new(m_c));
    }
    Ok((Pascal::new(max_dp), mdot_out))
}

/// Finds the common plenum `Delta P_core` `[Pa]` satisfying `sum_c mdot_c(Delta P_core) == mdot_tot` via Newton.
#[allow(
    clippy::too_many_arguments,
    reason = "common-plenum pressure-drop equilibrium Newton helper"
)]
fn solve_common_plenum_flow_split(
    channels: &[&ChannelHydraulics],
    eos: SodiumFinkLeibowitz,
    mdot_tot: f64,
    t_in: &[Kelvin],
    p_out: Pascal,
    t_na_profiles: &[&[f64]],
    rho_na_profiles: &[&[f64]],
    mu_na_profiles: &[&[f64]],
    mdot_guess: &[f64],
    mdot_prev_dt: Option<(&[KgPerS], f64)>,
) -> Result<(Pascal, Vec<KgPerS>), ThError> {
    let n_ch = channels.len();
    let caches: Vec<ChannelDpCache<'_>> = (0..n_ch)
        .map(|c| {
            let prev_c = mdot_prev_dt.map(|(v, dt)| (v[c].get(), dt));
            ChannelDpCache::try_new(
                channels[c],
                eos,
                prev_c,
                (t_na_profiles[c], rho_na_profiles[c], mu_na_profiles[c]),
                t_in[c].get(),
                p_out.get(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    if n_ch == 1 {
        let m_c = mdot_tot;
        let dp_0 = caches[0].eval_dp(m_c)?;
        return Ok((Pascal::new(dp_0), vec![KgPerS::new(m_c)]));
    }

    let n_ch_f = usize_to_f64(n_ch);
    let mut cur_guess: Vec<f64> = Vec::with_capacity(n_ch);
    let mut dp_avg = 0.0_f64;
    for c in 0..n_ch {
        let m_init = if mdot_guess[c].abs() > 0.0 {
            mdot_guess[c]
        } else {
            mdot_tot / n_ch_f
        };
        cur_guess.push(m_init);
        dp_avg += caches[c].eval_dp(m_init)? / n_ch_f;
    }

    let eval_core_sum_and_deriv =
        |dp: f64, last_m: &[f64]| -> Result<(f64, f64, Vec<f64>), ThError> {
            let results: Vec<Result<(f64, f64), ThError>> = map_channels(n_ch, |c| {
                solve_channel_mdot_for_dp_cached(&caches[c], dp, last_m[c])
            });
            let mut m_vec = Vec::with_capacity(n_ch);
            let mut sum_m = 0.0_f64;
            let mut sum_dm_ddp = 0.0_f64;
            for res in results {
                let (m_c, dm_ddp_c) = res?;
                // Canonical 0..n_ch reduction order for reproducible FP64 conservation.
                sum_m += m_c;
                sum_dm_ddp += dm_ddp_c;
                m_vec.push(m_c);
            }
            Ok((sum_m - mdot_tot, sum_dm_ddp, m_vec))
        };

    let mut dp = dp_avg;
    for _ in 0..40 {
        let (f, df, m_vec) = eval_core_sum_and_deriv(dp, &cur_guess)?;
        cur_guess = m_vec;
        if f.abs() <= 1.0e-11 * mdot_tot.abs().max(1.0) {
            return Ok((
                Pascal::new(dp),
                cur_guess.into_iter().map(KgPerS::new).collect(),
            ));
        }
        if !df.is_finite() || df <= 1.0e-12 {
            return Err(ThError::NonConverged(
                "non-monotonic core plenum flow-split Jacobian".to_string(),
            ));
        }
        let step = f / df;
        dp -= step;
        if step.abs() <= 1.0e-11 * dp.abs().max(1.0) {
            let (_, _, final_m) = eval_core_sum_and_deriv(dp, &cur_guess)?;
            return Ok((
                Pascal::new(dp),
                final_m.into_iter().map(KgPerS::new).collect(),
            ));
        }
    }

    Err(ThError::NonConverged(
        "common-plenum flow-split Newton exceeded max iterations".to_string(),
    ))
}

/// Reference-slice entry point for [`solve_core_flow_split`] avoiding [`ChannelHydraulics`] clones.
#[allow(
    clippy::too_many_arguments,
    reason = "internal slice-of-references flow-split entry point avoiding ChannelHydraulics clones"
)]
pub(crate) fn solve_core_flow_split_refs(
    channels: &[&ChannelHydraulics],
    mode: &FlowSplitMode,
    eos: SodiumFinkLeibowitz,
    mdot_core: KgPerS,
    t_in: &[Kelvin],
    p_out: Pascal,
    t_na_profiles: &[&[f64]],
    rho_na_profiles: &[&[f64]],
    mu_na_profiles: &[&[f64]],
    mdot_guess: &[f64],
    mdot_prev_dt: Option<(&[KgPerS], f64)>,
) -> Result<(Pascal, Vec<KgPerS>), ThError> {
    let n_ch = channels.len();
    if n_ch == 0
        || t_in.len() != n_ch
        || t_na_profiles.len() != n_ch
        || rho_na_profiles.len() != n_ch
        || mu_na_profiles.len() != n_ch
        || mdot_guess.len() != n_ch
    {
        return Err(ThError::InvalidInput(
            "flow-split array lengths mismatch channel count".to_string(),
        ));
    }
    let mdot_tot = mdot_core.get();
    if !mdot_tot.is_finite() {
        return Err(ThError::InvalidInput(
            "mdot_core must be finite".to_string(),
        ));
    }

    match mode {
        FlowSplitMode::PrescribedFractions(fracs) => solve_prescribed_flow_split(
            channels,
            fracs,
            eos,
            mdot_tot,
            t_in,
            p_out,
            t_na_profiles,
            rho_na_profiles,
            mu_na_profiles,
            mdot_prev_dt,
        ),
        FlowSplitMode::CommonPlenum => solve_common_plenum_flow_split(
            channels,
            eos,
            mdot_tot,
            t_in,
            p_out,
            t_na_profiles,
            rho_na_profiles,
            mu_na_profiles,
            mdot_guess,
            mdot_prev_dt,
        ),
    }
}

/// Solves multi-channel mass-flow split `mdot_c` and common plenum pressure drop `Delta P_core`
/// using deterministic canonical reduction `c = 0..n_channels`.
///
/// # Errors
/// Returns `ThError::InvalidInput` for mismatched lengths or invalid prescribed fractions, or
/// `ThError::NonConverged` if common-plenum Newton iteration fails to converge.
#[allow(
    clippy::too_many_arguments,
    reason = "multi-channel plenum flow-split requires channel list, mode, EOS, boundary conditions, and fluid profiles"
)]
pub fn solve_core_flow_split(
    channels: &[ChannelHydraulics],
    mode: &FlowSplitMode,
    eos: &SodiumFinkLeibowitz,
    mdot_core: KgPerS,
    t_in: &[Kelvin],
    p_out: Pascal,
    t_na_profiles: &[&[f64]],
    rho_na_profiles: &[&[f64]],
    mu_na_profiles: &[&[f64]],
    mdot_guess: &[f64],
    mdot_prev_dt: Option<(&[KgPerS], f64)>,
) -> Result<(Pascal, Vec<KgPerS>), ThError> {
    let ch_refs: Vec<&ChannelHydraulics> = channels.iter().collect();
    solve_core_flow_split_refs(
        &ch_refs,
        mode,
        *eos,
        mdot_core,
        t_in,
        p_out,
        t_na_profiles,
        rho_na_profiles,
        mu_na_profiles,
        mdot_guess,
        mdot_prev_dt,
    )
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_dp_cache_matches_pressure_and_boiling_across_regimes() {
        let eos = SodiumFinkLeibowitz;
        let bundle = BundleGeometry::superphenix_fissile();
        let n_z = 8_usize;
        let dz_m = vec![0.125_f64; n_z];
        let k_grid = vec![0.05_f64; n_z];
        let hyd =
            ChannelHydraulics::try_new(bundle, dz_m, 3.5, Some(k_grid), 10.0).unwrap();

        let p_out = Pascal::new(2.0e5);
        let t_in_k = 668.15_f64;
        let t_na: Vec<f64> = (0..n_z)
            .map(|j| t_in_k + 20.0 * usize_to_f64(j + 1))
            .collect();
        let rho_na: Vec<f64> = t_na
            .iter()
            .map(|&t| eos.density(Kelvin::new(t), p_out).unwrap())
            .collect();
        let mu_na: Vec<f64> = t_na
            .iter()
            .map(|&t| eos.viscosity(Kelvin::new(t), p_out).unwrap())
            .collect();

        // Span Re < 1e-3, pure laminar, mixed transition (varying mu_na across nodes), and pure turbulent.
        let test_flows = [0.0_f64, 1.0e-5, -0.4, 0.4, 3.5, 18.0, 42.0, -35.0];
        for &prev_dt in &[None, Some((15.0_f64, 0.05_f64))] {
            let cache = ChannelDpCache::try_new(
                &hyd,
                eos,
                prev_dt,
                (&t_na, &rho_na, &mu_na),
                t_in_k,
                p_out.get(),
            )
            .unwrap();
            for &m in &test_flows {
                let (dp_ref, _, _) = channel_pressure_and_boiling(
                    &hyd,
                    &eos,
                    m,
                    prev_dt,
                    &t_na,
                    &rho_na,
                    &mu_na,
                    t_in_k,
                    p_out.get(),
                    false,
                )
                .unwrap();
                let dp_fast = cache.eval_dp(m).unwrap();
                assert!(
                    (dp_fast - dp_ref).abs() <= 1.0e-12 * dp_ref.abs().max(1.0),
                    "eval_dp mismatch at m={m}: fast={dp_fast} vs ref={dp_ref}"
                );
                let (dp_d, slope) = cache.eval_dp_and_deriv(m).unwrap();
                assert!(
                    (dp_d - dp_ref).abs() <= 1.0e-12 * dp_ref.abs().max(1.0),
                    "eval_dp_and_deriv value mismatch at m={m}"
                );
                let eps = 1.0e-6 * m.abs().max(1.0);
                let slope_fd = (cache.eval_dp(m + eps).unwrap()
                    - cache.eval_dp(m - eps).unwrap())
                    / (2.0 * eps);
                assert!(
                    (slope - slope_fd).abs() <= 1.0e-6 * slope_fd.abs().max(1.0),
                    "derivative mismatch at m={m}: analytical={slope} vs fd={slope_fd}"
                );
            }
        }
    }
}
