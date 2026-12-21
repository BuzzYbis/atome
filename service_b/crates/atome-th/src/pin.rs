// SPDX-License-Identifier: MIT

//! 1D radial annular/solid fuel-pin finite-volume solver via Creusot-verified `TDMA` (`C11`).
//!
//! Implements `ATOME-SPEC-01` Sec. 5.2 and `ATOME-SPEC-02` Sec. 5.1 (`eq:tdma-system`, `Proof P5a`).
//! Assembles harmonic half-cell radial conductances across `[0..n_fuel)` and cladding
//! `[n_fuel..n_radial)` with an interfacial Ross–Stoute gas gap, iterates Picard on `k(T)`
//! and `h_gap(T)` via [`solve_tdma_f64`], checks solidus melt alarms, and in transient steps
//! returns the linearized wall-heat sensitivity `-d(q'_wall)/d(T_Na)` for implicit coolant coupling.

use crate::ThError;
use crate::materials::{Clad316TiSpec, GapModel, MoxFuelSpec};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::channel::check_melt_alarm_f64;
use atome_kernel::closures::{MoxKChebyshevTable, MoxKPin};
use atome_kernel::stall::picard_stop;
use atome_kernel::tdma::solve_tdma_f64;

// - constants section                                                                - //

/// Upper temperature of the fuel property correlations (Lucuta conductivity factors) `[K]`.
const FUEL_PROPERTY_T_MAX_K: f64 = 3100.0;

// - statics section                                                                  - //

thread_local! {
    static PIN_STEP_SCRATCH: std::cell::RefCell<PinStepScratch> =
        std::cell::RefCell::new(PinStepScratch::default());
}

// - structures section                                                               - //

/// Bitwise cache key for reusing a pin-constant [`MoxKChebyshevTable`] across solves.
#[derive(Clone, Copy, PartialEq, Eq)]
struct MoxKCacheKey {
    om: u64,
    porosity: u64,
    burnup: u64,
}

impl MoxKCacheKey {
    // constructors
    /// Packs `O/M`, porosity, and burnup IEEE-754 bit patterns into an exact equality key.
    fn from_fuel(fuel: &MoxFuelSpec) -> Self {
        Self {
            om: fuel.om_ratio.to_bits(),
            porosity: fuel.porosity.to_bits(),
            burnup: fuel.burnup_gwd_thm.to_bits(),
        }
    }
}

/// Fuel pin radial geometry specification (`[R_in, R_fo] U [R_ci, R_co]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinGeometry {
    /// Central void radius `R_in` `[m]` (`0.0` for solid blanket pins; `> 0.0` for annular MOX).
    pub r_in_m: f64,
    /// Fuel pellet outer radius `R_fo` `[m]`.
    pub r_fo_m: f64,
    /// Cladding inner radius `R_ci` `[m]`.
    pub r_ci_m: f64,
    /// Cladding outer radius `R_co` `[m]`.
    pub r_co_m: f64,
    /// Number of fuel pellet radial FVM shells (`>= 2`).
    pub n_fuel: usize,
    /// Number of cladding radial FVM shells (`>= 1`).
    pub n_clad: usize,
    /// Optional geometric rim-clustering ratio toward `R_fo` (`1.0` = uniform; `0.5 < rho < 1.0` clusters near rim).
    pub rim_cluster_ratio: f64,
}

impl PinGeometry {
    // constructors
    /// Superphénix 271-pin annular MOX fuel pin (`R_in = 1.00 mm`, `R_fo = 3.57 mm`,
    /// `R_ci = 3.685 mm`, `R_co = 4.25 mm`; `0.565 mm` clad wall, `115 um` cold radial gap,
    /// `ATOME-SPEC-01` Table 1.1).
    #[must_use]
    pub fn superphenix_mox(n_fuel: usize, n_clad: usize) -> Self {
        Self {
            r_in_m: 1.00e-3,
            r_fo_m: 3.57e-3,
            r_ci_m: 3.685e-3,
            r_co_m: 4.25e-3,
            n_fuel,
            n_clad,
            rim_cluster_ratio: 1.0,
        }
    }

    /// Superphénix 91-pin solid depleted-UO2 radial blanket pin (`R_in = 0.0`, `R_fo = 7.18 mm`,
    /// `R_ci = 7.33 mm`, `R_co = 7.9175 mm`, `ATOME-SPEC-01` Table 1.1).
    #[must_use]
    pub fn superphenix_blanket(n_fuel: usize, n_clad: usize) -> Self {
        Self {
            r_in_m: 0.0,
            r_fo_m: 7.18e-3,
            r_ci_m: 7.33e-3,
            r_co_m: 7.9175e-3,
            n_fuel,
            n_clad,
            rim_cluster_ratio: 1.0,
        }
    }

    // functions
    /// Validates dimensions and node counts (`N_r >= 3`, strictly increasing radii).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if node counts, radii ordering, or `rim_cluster_ratio` are invalid.
    pub fn validate(&self) -> Result<(), ThError> {
        if self.n_fuel < 2 || self.n_clad < 1 {
            return Err(ThError::InvalidInput(format!(
                "pin mesh requires n_fuel >= 2 and n_clad >= 1 (got {}, {})",
                self.n_fuel, self.n_clad
            )));
        }
        if !self.r_in_m.is_finite()
            || !self.r_fo_m.is_finite()
            || !self.r_ci_m.is_finite()
            || !self.r_co_m.is_finite()
            || self.r_in_m < 0.0
            || self.r_in_m >= self.r_fo_m
            || self.r_ci_m < self.r_fo_m
            || self.r_co_m <= self.r_ci_m
        {
            return Err(ThError::InvalidInput(
                "pin radii must satisfy 0 <= r_in < r_fo <= r_ci < r_co".to_string(),
            ));
        }
        if !self.rim_cluster_ratio.is_finite()
            || self.rim_cluster_ratio <= 0.0
            || self.rim_cluster_ratio > 2.0
        {
            return Err(ThError::InvalidInput(format!(
                "rim_cluster_ratio={} outside (0, 2]",
                self.rim_cluster_ratio
            )));
        }
        Ok(())
    }

    /// Total radial unknowns `N_r = n_fuel + n_clad`.
    #[must_use]
    pub fn n_radial(&self) -> usize {
        self.n_fuel + self.n_clad
    }
}

/// Precomputed radial finite-volume shell geometry for fuel `[0..n_fuel)` and clad `[n_fuel..n_radial)`.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialMesh {
    /// Validated fuel-pin radial geometry specification.
    pub geom: PinGeometry,
    /// Shell inner face radii `r_{k-1/2}` `[n_radial]`.
    pub r_lo: Vec<f64>,
    /// Shell outer face radii `r_{k+1/2}` `[n_radial]`.
    pub r_hi: Vec<f64>,
    /// Shell midpoint radii `0.5 * (r_lo + r_hi)` `[n_radial]`.
    pub r_mid: Vec<f64>,
    /// Shell radial thicknesses `r_hi - r_lo` `[n_radial]`.
    pub dr: Vec<f64>,
    /// Shell cross-sectional annular areas `pi * (r_hi^2 - r_lo^2)` `[n_radial]`.
    pub area: Vec<f64>,
    /// Total fuel cross-sectional area `pi * (r_fo^2 - r_in^2)`.
    pub area_fuel: f64,
}

impl RadialMesh {
    // constructors
    /// Builds fuel and cladding FVM shells (supporting uniform or rim-clustered fuel shells).
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if geometry validation fails or `n_fuel` overflows `i32`.
    pub fn try_new(geom: PinGeometry) -> Result<Self, ThError> {
        geom.validate()?;
        let nr = geom.n_radial();
        let mut r_lo = Vec::with_capacity(nr);
        let mut r_hi = Vec::with_capacity(nr);
        let mut r_mid = Vec::with_capacity(nr);
        let mut dr = Vec::with_capacity(nr);
        let mut area = Vec::with_capacity(nr);

        let f_span = geom.r_fo_m - geom.r_in_m;
        // Build fuel shell widths proportional to rho^(n_fuel - 1 - k), so rho < 1 clusters near R_fo.
        let mut fuel_weights = Vec::with_capacity(geom.n_fuel);
        let mut w_sum = 0.0_f64;
        for k in 0..geom.n_fuel {
            let exp = i32::try_from(geom.n_fuel - 1 - k).map_err(|_| {
                ThError::InvalidInput(format!("n_fuel={} exceeds i32::MAX", geom.n_fuel))
            })?;
            let w = geom.rim_cluster_ratio.powi(exp);
            fuel_weights.push(w);
            w_sum += w;
        }
        let mut cur_r = geom.r_in_m;
        for (k, &w) in fuel_weights.iter().enumerate() {
            let next_r = if k + 1 == geom.n_fuel {
                geom.r_fo_m
            } else {
                cur_r + f_span * (w / w_sum)
            };
            let width = next_r - cur_r;
            r_lo.push(cur_r);
            r_hi.push(next_r);
            r_mid.push(f64::midpoint(cur_r, next_r));
            dr.push(width);
            area.push(std::f64::consts::PI * (next_r * next_r - cur_r * cur_r));
            cur_r = next_r;
        }

        let dr_clad = (geom.r_co_m - geom.r_ci_m) / usize_to_f64(geom.n_clad);
        cur_r = geom.r_ci_m;
        for k in 0..geom.n_clad {
            let next_r = if k + 1 == geom.n_clad {
                geom.r_co_m
            } else {
                cur_r + dr_clad
            };
            let width = next_r - cur_r;
            r_lo.push(cur_r);
            r_hi.push(next_r);
            r_mid.push(f64::midpoint(cur_r, next_r));
            dr.push(width);
            area.push(std::f64::consts::PI * (next_r * next_r - cur_r * cur_r));
            cur_r = next_r;
        }

        let area_fuel = std::f64::consts::PI
            * (geom.r_fo_m * geom.r_fo_m - geom.r_in_m * geom.r_in_m);
        Ok(Self {
            geom,
            r_lo,
            r_hi,
            r_mid,
            dr,
            area,
            area_fuel,
        })
    }
}

/// Configuration for the 1D radial pin TDMA + Picard solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinSolverConfig {
    /// Time integration weight (`0.5` Crank–Nicolson, `1.0` Backward Euler; steady solves force `1.0`).
    pub theta: f64,
    /// Inner Picard convergence threshold `max_k |T^{(m+1)}_k - T^{(m)}_k|` `[K]`.
    pub picard_tol_k: f64,
    /// Maximum inner Picard iterations for temperature-dependent `k(T)` and `h_gap(T)`.
    pub max_picard_iters: usize,
    /// Enable hard solidus melting alarm checks (`T_fuel < T_solidus`, `T_clad < 1683 K`).
    pub check_melt: bool,
    /// Opt-in Chebyshev `MOX k(T)` table (`max rel err 6.9e-15`); default `false` keeps exact `mox_k_f64`.
    pub use_mox_k_chebyshev: bool,
}

impl Default for PinSolverConfig {
    // required functions
    fn default() -> Self {
        Self {
            theta: 0.5,
            picard_tol_k: 1.0e-3,
            max_picard_iters: 32,
            check_melt: true,
            use_mox_k_chebyshev: false,
        }
    }
}

impl PinSolverConfig {
    // constructors
    /// High-precision verification settings (`1e-11 K` inner Picard tolerance).
    #[must_use]
    pub fn verification() -> Self {
        Self {
            theta: 0.5,
            picard_tol_k: 1.0e-11,
            max_picard_iters: 64,
            check_melt: true,
            use_mox_k_chebyshev: false,
        }
    }
}

/// Output summary from one axial node's radial fuel-pin solve.
#[derive(Clone, Debug, PartialEq)]
pub struct PinSolution {
    /// Cell-center shell temperatures `[K]` of length `n_radial`.
    pub t_shells: Vec<f64>,
    /// Volume-averaged effective fuel Doppler temperature `T_eff` `[K]` (`Eq. 6.1`).
    pub t_eff_k: f64,
    /// Peak fuel pellet temperature `max_{k < n_fuel} T_k` `[K]`.
    pub t_fuel_max_k: f64,
    /// Reconstructed fuel outer surface temperature `T_fo` `[K]`.
    pub t_fo_k: f64,
    /// Reconstructed cladding inner surface temperature `T_ci` `[K]`.
    pub t_ci_k: f64,
    /// Volume-averaged cladding temperature `T_clad` `[K]`.
    pub t_clad_avg_k: f64,
    /// Reconstructed cladding outer surface temperature `T_co` `[K]`.
    pub t_clad_outer_k: f64,
    /// Cladding-to-coolant wall heat flux `q''_w` `[W/m^2]`.
    pub q_wall_w_m2: f64,
    /// Converged gap heat-transfer coefficient `h_gap` `[W/(m^2*K)]`.
    pub h_gap_w_m2k: f64,
    /// Linearized wall-heat sensitivity `-d(q'_wall)/d(T_Na)` `[W/(m*K)]` (`0.0` in steady state).
    pub dq_wall_dt_na_w_mk: f64,
    /// Number of inner Picard iterations performed.
    pub picard_iters: usize,
}

/// Interfacial temperatures and outer-wall conductance returned by [`evaluate_conductances_into`].
#[derive(Clone, Copy, Debug)]
struct PinScalarConductances {
    /// Series cladding-to-coolant outer conductance `G_conv` `[W/(m*K)]`.
    g_conv: f64,
    /// Converged `h_gap` `[W/(m^2*K)]`.
    h_gap: f64,
    /// Reconstructed pellet outer surface `T_fo` `[K]`.
    t_fo: f64,
    /// Reconstructed cladding inner surface `T_ci` `[K]`.
    t_ci: f64,
}

/// Reusable scratch arrays for steady and transient radial pin `TDMA` Picard solves.
pub(crate) struct PinSteadyWorkspace {
    pub(crate) q_shells: Vec<f64>,
    pub(crate) k_shell: Vec<f64>,
    pub(crate) g_face: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) t_next: Vec<f64>,
    pub(crate) cp_ws: Vec<f64>,
    pub(crate) dp_ws: Vec<f64>,
    pub(crate) t_init_buf: Vec<f64>,
    cheb_cache: Option<(MoxKCacheKey, Box<MoxKChebyshevTable>)>,
}

impl PinSteadyWorkspace {
    // constructors
    /// Allocates zero-initialized workspace vectors for `nr` radial shells.
    pub(crate) fn new(nr: usize) -> Self {
        Self {
            q_shells: vec![0.0_f64; nr],
            k_shell: vec![0.0_f64; nr],
            g_face: vec![0.0_f64; nr.saturating_sub(1)],
            a: vec![0.0_f64; nr],
            b: vec![0.0_f64; nr],
            c: vec![0.0_f64; nr],
            d: vec![0.0_f64; nr],
            t_next: vec![0.0_f64; nr],
            cp_ws: vec![0.0_f64; nr],
            dp_ws: vec![0.0_f64; nr],
            t_init_buf: vec![0.0_f64; nr],
            cheb_cache: None,
        }
    }

    // functions
    /// Resizes all scratch arrays to `nr` radial shells when dimensions change.
    fn resize(&mut self, nr: usize) {
        if self.a.len() == nr {
            return;
        }
        self.q_shells.resize(nr, 0.0);
        self.k_shell.resize(nr, 0.0);
        self.g_face.resize(nr.saturating_sub(1), 0.0);
        self.a.resize(nr, 0.0);
        self.b.resize(nr, 0.0);
        self.c.resize(nr, 0.0);
        self.d.resize(nr, 0.0);
        self.t_next.resize(nr, 0.0);
        self.cp_ws.resize(nr, 0.0);
        self.dp_ws.resize(nr, 0.0);
        self.t_init_buf.resize(nr, 0.0);
    }
}

/// Reusable buffers of one transient pin step (one set per thread: the per-call allocations
/// were `~5 %` of the coupled transient's CPU time).
#[derive(Default)]
struct PinStepScratch {
    ws: Option<PinSteadyWorkspace>,
    explicit_flux: Vec<f64>,
    g_face_cur: Vec<f64>,
    cheb_cache: Option<(MoxKCacheKey, Box<MoxKChebyshevTable>)>,
}

// - enumerations section                                                             - //

/// Pin-constant MOX thermal conductivity evaluator hoisted once per pin solve
/// (`toward-m10.md` §3.2 E bit-exact `MoxKPin` by default, or opt-in §3.5 Chebyshev table
/// when `ATOME_MOX_K_CHEBYSHEV=1`).
enum PreparedFuelK<'a> {
    Override(f64),
    Exact {
        pin: MoxKPin,
        scale: f64,
    },
    Chebyshev {
        table: &'a MoxKChebyshevTable,
        scale: f64,
    },
}

impl<'a> PreparedFuelK<'a> {
    // constructors
    /// Selects override, exact [`MoxKPin`], or cached [`MoxKChebyshevTable`] for `fuel`.
    fn prepare(
        fuel: &MoxFuelSpec,
        use_chebyshev: bool,
        cheb_cache: &'a mut Option<(MoxKCacheKey, Box<MoxKChebyshevTable>)>,
    ) -> Result<Self, ThError> {
        if !fuel.k_scale.is_finite() || fuel.k_scale <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "fuel k_scale={} must be finite and > 0",
                fuel.k_scale
            )));
        }
        if let Some(k) = fuel.k_override_w_mk {
            if !k.is_finite() || k <= 0.0 {
                return Err(ThError::InvalidInput(format!(
                    "fuel k_override={k} must be finite and > 0"
                )));
            }
            return Ok(Self::Override(k * fuel.k_scale));
        }
        let x_stoich = 2.0 - fuel.om_ratio;
        if use_chebyshev {
            let key = MoxKCacheKey::from_fuel(fuel);
            let needs_rebuild = !matches!(cheb_cache.as_ref(), Some((k, _)) if *k == key);
            if needs_rebuild {
                let table = MoxKChebyshevTable::try_new(
                    x_stoich,
                    fuel.porosity,
                    fuel.burnup_gwd_thm,
                )?;
                *cheb_cache = Some((key, Box::new(table)));
            }
            let (_, table) = cheb_cache.as_ref().ok_or_else(|| {
                ThError::InvalidInput("missing MOX Chebyshev table".to_string())
            })?;
            return Ok(Self::Chebyshev {
                table: table.as_ref(),
                scale: fuel.k_scale,
            });
        }
        let pin = MoxKPin::try_new(x_stoich, fuel.porosity, fuel.burnup_gwd_thm)?;
        Ok(Self::Exact {
            pin,
            scale: fuel.k_scale,
        })
    }

    // functions
    /// Evaluates scaled fuel thermal conductivity `k(T)` `[W/(m*K)]` at `t_k` `[K]`.
    #[inline]
    fn eval(&self, t_k: f64) -> Result<f64, ThError> {
        match self {
            Self::Override(k) => Ok(*k),
            Self::Exact { pin, scale } => Ok(pin.eval(t_k)? * *scale),
            Self::Chebyshev { table, scale } => Ok(table.eval(t_k)? * *scale),
        }
    }
}

// - functions section                                                                - //

/// Largest temperature update and hottest new temperature of one Picard iteration.
fn picard_update_norms(t_cur: &[f64], t_next: &[f64]) -> (f64, f64) {
    t_cur
        .iter()
        .zip(t_next)
        .fold((0.0_f64, 0.0_f64), |(d, m), (&o, &n)| {
            (d.max((n - o).abs()), m.max(n.abs()))
        })
}

/// Temperature at which the fuel properties are evaluated: `t` itself, or, when the melt alarm is
/// off (M8c BEPU replicas), `t` held at the correlations' 3,100 K limit, so a replica past the
/// solidus still completes and reports its (negative) margin to melting.
fn fuel_property_t(t: f64, config: &PinSolverConfig) -> f64 {
    if config.check_melt {
        t
    } else {
        t.min(FUEL_PROPERTY_T_MAX_K)
    }
}

/// Series cladding-to-coolant conductance `G_conv` of the outer shell `[W/(m*K)]`.
fn conv_conductance(mesh: &RadialMesh, h_conv_w_m2k: f64, k_last: f64) -> f64 {
    let nr = mesh.geom.n_radial();
    (2.0 * std::f64::consts::PI * mesh.geom.r_co_m * h_conv_w_m2k)
        / (1.0 + h_conv_w_m2k * mesh.dr[nr - 1] / (2.0 * k_last))
}

/// Evaluates per-shell `k(T)`, reconstructed `(T_fo, T_ci)`, gap conductance `h_gap`,
/// harmonic interior face conductances `g_face` `[W/(m*K)]`, and outer `G_conv`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal in-place conductance evaluator reusing k_shell and g_face workspace slices"
)]
fn evaluate_conductances_into(
    mesh: &RadialMesh,
    t_state: &[f64],
    fuel_k: &PreparedFuelK<'_>,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    h_conv_w_m2k: f64,
    k_shell: &mut [f64],
    g_face: &mut [f64],
    config: &PinSolverConfig,
) -> Result<PinScalarConductances, ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    for (idx, &t) in t_state.iter().enumerate() {
        k_shell[idx] = if idx < nf {
            fuel_k.eval(fuel_property_t(t, config))?
        } else {
            clad.conductivity(t)?
        };
    }

    // Reconstruct preliminary interface temperatures (refined during Picard iterations).
    let k_fo = k_shell[nf - 1];
    let k_ci = k_shell[nf];
    let t_f_cell = t_state[nf - 1];
    let t_c_cell = t_state[nf];
    let h_gap_guess = gap.eval(
        t_f_cell,
        t_c_cell,
        k_fo,
        k_ci,
        mesh.geom.r_fo_m,
        mesh.geom.r_ci_m,
    )?;
    let denom_gap = 1.0
        + h_gap_guess
            * (mesh.dr[nf - 1] / (2.0 * k_fo)
                + (mesh.geom.r_fo_m / mesh.geom.r_ci_m) * mesh.dr[nf] / (2.0 * k_ci));
    let g_gap_prelim =
        (2.0 * std::f64::consts::PI * mesh.geom.r_fo_m * h_gap_guess) / denom_gap;
    let q_fo_flux = (g_gap_prelim / (2.0 * std::f64::consts::PI * mesh.geom.r_fo_m))
        * (t_f_cell - t_c_cell);
    let t_fo = t_f_cell - q_fo_flux * mesh.dr[nf - 1] / (2.0 * k_fo);
    let t_ci = t_c_cell
        + (mesh.geom.r_fo_m / mesh.geom.r_ci_m) * q_fo_flux * mesh.dr[nf] / (2.0 * k_ci);
    let (t_fo_pos, t_ci_pos) = if t_fo > 100.0 && t_ci > 100.0 {
        (t_fo, t_ci)
    } else {
        (t_f_cell, t_c_cell)
    };
    let h_gap = gap.eval(
        t_fo_pos,
        t_ci_pos,
        k_fo,
        k_ci,
        mesh.geom.r_fo_m,
        mesh.geom.r_ci_m,
    )?;

    for k in 0..(nr - 1) {
        g_face[k] = if k + 1 == nf {
            // Gas gap between pellet outer shell and cladding inner shell (`ATOME-SPEC-02` Eq. 5.2).
            let denom = 1.0
                + h_gap
                    * (mesh.dr[k] / (2.0 * k_shell[k])
                        + (mesh.geom.r_fo_m / mesh.geom.r_ci_m) * mesh.dr[k + 1]
                            / (2.0 * k_shell[k + 1]));
            (2.0 * std::f64::consts::PI * mesh.geom.r_fo_m * h_gap) / denom
        } else {
            // Solid-solid harmonic half-cell conductance (`Proof P5a`).
            let r_iface = mesh.r_hi[k];
            let res =
                mesh.dr[k] / (2.0 * k_shell[k]) + mesh.dr[k + 1] / (2.0 * k_shell[k + 1]);
            (2.0 * std::f64::consts::PI * r_iface) / res
        };
    }

    let g_conv = conv_conductance(mesh, h_conv_w_m2k, k_shell[nr - 1]);

    Ok(PinScalarConductances {
        g_conv,
        h_gap,
        t_fo: t_fo_pos,
        t_ci: t_ci_pos,
    })
}

/// Aggregates area-weighted fuel/clad temperatures, outer wall heat flux `q''_w` `[W/m^2]`,
/// and enforces solidus melting alarms when `check_melt` is enabled.
#[allow(
    clippy::too_many_arguments,
    reason = "internal helper summarizing pin shell temperatures, boundary heat flux, and melt limits"
)]
fn summarize_pin_solution(
    mesh: &RadialMesh,
    t_shells: Vec<f64>,
    cond: &PinScalarConductances,
    t_na_k: f64,
    h_conv_w_m2k: f64,
    dq_wall_dt_na_w_mk: f64,
    picard_iters: usize,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    check_melt: bool,
) -> Result<PinSolution, ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    let mut fuel_t_a = 0.0_f64;
    let mut t_fuel_max_k = f64::NEG_INFINITY;
    for (&t_k, &area_k) in t_shells[..nf].iter().zip(mesh.area[..nf].iter()) {
        fuel_t_a += t_k * area_k;
        if t_k > t_fuel_max_k {
            t_fuel_max_k = t_k;
        }
    }
    let t_eff_k = fuel_t_a / mesh.area_fuel;

    let mut clad_t_a = 0.0_f64;
    let mut clad_area = 0.0_f64;
    let mut t_clad_max_k = f64::NEG_INFINITY;
    for (&t_k, &area_k) in t_shells[nf..nr].iter().zip(mesh.area[nf..nr].iter()) {
        clad_t_a += t_k * area_k;
        clad_area += area_k;
        if t_k > t_clad_max_k {
            t_clad_max_k = t_k;
        }
    }
    let t_clad_avg_k = clad_t_a / clad_area;

    let q_wall_w_m2 = (cond.g_conv / (2.0 * std::f64::consts::PI * mesh.geom.r_co_m))
        * (t_shells[nr - 1] - t_na_k);
    let t_clad_outer_k = t_na_k + q_wall_w_m2 / h_conv_w_m2k;

    if check_melt {
        let t_sol_fuel = fuel.solidus_temp()?.get();
        let _ = check_melt_alarm_f64(t_fuel_max_k.max(cond.t_fo), t_sol_fuel).map_err(
            |e| {
                tracing::warn!(
                    t_fuel_max_k = t_fuel_max_k.max(cond.t_fo),
                    t_solidus_k = t_sol_fuel,
                    error = %e,
                    "fuel melt alarm triggered"
                );
                e
            },
        )?;
        let _ = check_melt_alarm_f64(
            t_clad_max_k.max(cond.t_ci).max(t_clad_outer_k),
            clad.solidus_k,
        )?;
    }

    Ok(PinSolution {
        t_shells,
        t_eff_k,
        t_fuel_max_k,
        t_fo_k: cond.t_fo,
        t_ci_k: cond.t_ci,
        t_clad_avg_k,
        t_clad_outer_k,
        q_wall_w_m2,
        h_gap_w_m2k: cond.h_gap,
        dq_wall_dt_na_w_mk,
        picard_iters,
    })
}

/// Solves steady-state 1D radial conduction for a uniform fuel volumetric power density `q_fuel_w_m3`.
///
/// # Errors
/// Returns `ThError::InvalidInput`, `ThError::MeltAlarm`, or `ThError::NonConverged` on invalid input,
/// temperature limit violation, or failed Picard convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "steady pin solver requires mesh, power density, coolant BC, material specs, and solver config"
)]
pub fn solve_pin_steady(
    mesh: &RadialMesh,
    q_fuel_w_m3: f64,
    t_na_k: f64,
    h_conv_w_m2k: f64,
    t_init: Option<&[f64]>,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
) -> Result<PinSolution, ThError> {
    let mut ws = PinSteadyWorkspace::new(mesh.geom.n_radial());
    solve_pin_steady_with_ws(
        mesh,
        q_fuel_w_m3,
        t_na_k,
        h_conv_w_m2k,
        t_init,
        fuel,
        clad,
        gap,
        config,
        &mut ws,
    )
}

/// Workspace-reusing variant of [`solve_pin_steady`] for channel-level axial sweeps.
#[allow(
    clippy::too_many_arguments,
    reason = "internal steady pin solver reusing channel-level Picard workspace"
)]
pub(crate) fn solve_pin_steady_with_ws(
    mesh: &RadialMesh,
    q_fuel_w_m3: f64,
    t_na_k: f64,
    h_conv_w_m2k: f64,
    t_init: Option<&[f64]>,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
    ws: &mut PinSteadyWorkspace,
) -> Result<PinSolution, ThError> {
    if !q_fuel_w_m3.is_finite() || q_fuel_w_m3 < 0.0 {
        return Err(ThError::InvalidInput(format!(
            "q_fuel_w_m3={q_fuel_w_m3} must be finite and >= 0"
        )));
    }
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    ws.resize(nr);
    ws.q_shells[..nf].fill(q_fuel_w_m3);
    ws.q_shells[nf..nr].fill(0.0);
    let q_len = nr;
    // Temporarily borrow q_shells separately via copy only in transient; here pass via std::mem::take to avoid clone.
    let q_buf = std::mem::take(&mut ws.q_shells);
    let res = solve_pin_steady_shell_sources_with_ws(
        mesh,
        &q_buf[..q_len],
        t_na_k,
        h_conv_w_m2k,
        t_init,
        fuel,
        clad,
        gap,
        config,
        ws,
    );
    ws.q_shells = q_buf;
    res
}

/// Checks fuel `[0..nf)` and cladding `[nf..)` shell temperatures against solidus limits `[K]`.
fn check_shell_melt(
    t_cur: &[f64],
    nf: usize,
    t_sol_fuel: Option<f64>,
    t_sol_clad: f64,
) -> Result<(), ThError> {
    if let Some(t_sol) = t_sol_fuel {
        let mut fuel_max = f64::NEG_INFINITY;
        for &t in t_cur.iter().take(nf) {
            if !t.is_finite() || t >= t_sol {
                let _ = check_melt_alarm_f64(t, t_sol)?;
            }
            fuel_max = fuel_max.max(t);
        }
        if nf > 0 {
            let _ = check_melt_alarm_f64(fuel_max, t_sol)?;
        }
        let mut clad_max = f64::NEG_INFINITY;
        for &t in t_cur.iter().skip(nf) {
            if !t.is_finite() || t >= t_sol_clad {
                let _ = check_melt_alarm_f64(t, t_sol_clad)?;
            }
            clad_max = clad_max.max(t);
        }
        if t_cur.len() > nf {
            let _ = check_melt_alarm_f64(clad_max, t_sol_clad)?;
        }
    }
    Ok(())
}

/// Steady-state pin solver accepting explicit volumetric heat sources `q_shells` `[W/m^3]` per shell.
///
/// # Errors
/// Returns `ThError::InvalidInput`, `ThError::MeltAlarm`, or `ThError::NonConverged` on invalid input,
/// temperature limit violation, or failed Picard convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "steady shell-source pin solver requires mesh, per-shell power, coolant BC, material specs, and solver config"
)]
pub fn solve_pin_steady_shell_sources(
    mesh: &RadialMesh,
    q_shells_w_m3: &[f64],
    t_na_k: f64,
    h_conv_w_m2k: f64,
    t_init: Option<&[f64]>,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
) -> Result<PinSolution, ThError> {
    let mut ws = PinSteadyWorkspace::new(mesh.geom.n_radial());
    solve_pin_steady_shell_sources_with_ws(
        mesh,
        q_shells_w_m3,
        t_na_k,
        h_conv_w_m2k,
        t_init,
        fuel,
        clad,
        gap,
        config,
        &mut ws,
    )
}

/// Workspace-reusing Picard loop backing [`solve_pin_steady_shell_sources`].
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-backed steady pin shell-source Picard loop"
)]
fn solve_pin_steady_shell_sources_with_ws(
    mesh: &RadialMesh,
    q_shells_w_m3: &[f64],
    t_na_k: f64,
    h_conv_w_m2k: f64,
    t_init: Option<&[f64]>,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
    ws: &mut PinSteadyWorkspace,
) -> Result<PinSolution, ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    if q_shells_w_m3.len() != nr || q_shells_w_m3.iter().any(|v| !v.is_finite()) {
        return Err(ThError::InvalidInput(
            "q_shells_w_m3 length mismatch or non-finite value".to_string(),
        ));
    }
    if !t_na_k.is_finite()
        || t_na_k <= 0.0
        || !h_conv_w_m2k.is_finite()
        || h_conv_w_m2k <= 0.0
    {
        return Err(ThError::InvalidInput(
            "t_na_k and h_conv_w_m2k must be finite and > 0".to_string(),
        ));
    }
    if config.max_picard_iters == 0 {
        return Err(ThError::NonConverged(
            "pin steady Picard performed zero iterations".to_string(),
        ));
    }

    let mut t_cur = match t_init {
        Some(init) => {
            if init.len() != nr || init.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(ThError::InvalidInput(
                    "invalid initial pin temperature slice".to_string(),
                ));
            }
            init.to_vec()
        }
        None => vec![t_na_k.max(400.0); nr],
    };
    ws.resize(nr);

    let t_sol_fuel = if config.check_melt {
        Some(fuel.solidus_temp()?.get())
    } else {
        None
    };
    check_shell_melt(&t_cur, nf, t_sol_fuel, clad.solidus_k)?;
    let fuel_k =
        PreparedFuelK::prepare(fuel, config.use_mox_k_chebyshev, &mut ws.cheb_cache)?;
    let mut cond = evaluate_conductances_into(
        mesh,
        &t_cur,
        &fuel_k,
        clad,
        gap,
        h_conv_w_m2k,
        &mut ws.k_shell,
        &mut ws.g_face,
        config,
    )?;

    let mut iters_done = 0;
    let mut prev_diff = f64::INFINITY;
    let mut converged = false;
    for iter in 0..config.max_picard_iters {
        iters_done = iter + 1;
        for (k, &q_k) in q_shells_w_m3.iter().enumerate().take(nr) {
            let g_in = if k == 0 { 0.0 } else { ws.g_face[k - 1] };
            let g_out = if k + 1 < nr { ws.g_face[k] } else { 0.0 };
            let g_wall = if k + 1 == nr { cond.g_conv } else { 0.0 };
            ws.a[k] = -g_in;
            ws.c[k] = -g_out;
            ws.b[k] = g_in + g_out + g_wall;
            ws.d[k] = mesh.area[k] * q_k + g_wall * t_na_k;
        }

        solve_tdma_f64(
            &ws.a,
            &ws.b,
            &ws.c,
            &ws.d,
            &mut ws.t_next,
            &mut ws.cp_ws,
            &mut ws.dp_ws,
        )?;
        let (max_diff, t_max) = picard_update_norms(&t_cur, &ws.t_next);
        t_cur.copy_from_slice(&ws.t_next);
        check_shell_melt(&t_cur, nf, t_sol_fuel, clad.solidus_k)?;
        cond = evaluate_conductances_into(
            mesh,
            &t_cur,
            &fuel_k,
            clad,
            gap,
            h_conv_w_m2k,
            &mut ws.k_shell,
            &mut ws.g_face,
            config,
        )?;
        if picard_stop(max_diff, prev_diff, config.picard_tol_k, nr, t_max) {
            converged = true;
            break;
        }
        prev_diff = max_diff;
    }

    if !converged {
        return Err(ThError::NonConverged(format!(
            "pin steady Picard did not converge in {} iterations (last max_diff={prev_diff:.3e} K, tol={:.3e} K)",
            config.max_picard_iters, config.picard_tol_k
        )));
    }

    summarize_pin_solution(
        mesh,
        t_cur,
        &cond,
        t_na_k,
        h_conv_w_m2k,
        0.0,
        iters_done,
        fuel,
        clad,
        config.check_melt,
    )
}

/// Pure, rollback-safe implicit time step `[t_n, t_{n+1}]` for 1D radial fuel pin conduction
/// (`Crank-Nicolson` when `config.theta = 0.5`, `Backward Euler` when `config.theta = 1.0`).
///
/// # Errors
/// Returns `ThError::InvalidInput`, `ThError::MeltAlarm`, or `ThError::NonConverged` on invalid input,
/// temperature limit violation, or failed Picard convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "transient pin solver requires previous state, endpoints for power and coolant BC, dt, material specs, and config"
)]
pub fn solve_pin_step(
    mesh: &RadialMesh,
    t_prev: &[f64],
    q_fuel_prev_w_m3: f64,
    q_fuel_next_w_m3: f64,
    t_na_prev_k: f64,
    t_na_next_k: f64,
    h_conv_prev_w_m2k: f64,
    h_conv_next_w_m2k: f64,
    dt_s: f64,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
) -> Result<PinSolution, ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    thread_local! {
        static PIN_STEP_SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    PIN_STEP_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (q_prev, q_next) = &mut *guard;
        q_prev.clear();
        q_prev.resize(nr, 0.0_f64);
        q_next.clear();
        q_next.resize(nr, 0.0_f64);
        for k in 0..nf {
            q_prev[k] = q_fuel_prev_w_m3;
            q_next[k] = q_fuel_next_w_m3;
        }
        solve_pin_step_shell_sources(
            mesh,
            t_prev,
            q_prev,
            q_next,
            t_na_prev_k,
            t_na_next_k,
            h_conv_prev_w_m2k,
            h_conv_next_w_m2k,
            dt_s,
            fuel,
            clad,
            gap,
            config,
        )
    })
}

/// Explicit `(1 - theta)` part of the conduction and wall fluxes at `t_prev`, written into
/// `explicit_flux`. Returns the `t_prev` conductances (`ws.k_shell`, `ws.g_face` hold their fields)
/// when they were evaluated, i.e. when `one_m_theta > 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit flux of the previous step needs the mesh, state, boundary, weights, materials, workspace, output and solver settings"
)]
fn compute_explicit_pin_flux(
    mesh: &RadialMesh,
    t_prev: &[f64],
    prev_bc: (f64, f64),
    one_m_theta: f64,
    mats: (&PreparedFuelK<'_>, &Clad316TiSpec, &GapModel),
    ws: &mut PinSteadyWorkspace,
    explicit_flux: &mut [f64],
    config: &PinSolverConfig,
) -> Result<Option<PinScalarConductances>, ThError> {
    let (fuel_k, clad, gap) = mats;
    let (t_na_prev_k, h_conv_prev_w_m2k) = prev_bc;
    let nr = mesh.geom.n_radial();
    explicit_flux.fill(0.0);
    if one_m_theta > 0.0 {
        let cond_prev = evaluate_conductances_into(
            mesh,
            t_prev,
            fuel_k,
            clad,
            gap,
            h_conv_prev_w_m2k,
            &mut ws.k_shell,
            &mut ws.g_face,
            config,
        )?;
        for k in 0..nr {
            let l_in = if k == 0 {
                0.0
            } else {
                ws.g_face[k - 1] * (t_prev[k - 1] - t_prev[k])
            };
            let l_out = if k + 1 < nr {
                ws.g_face[k] * (t_prev[k + 1] - t_prev[k])
            } else {
                cond_prev.g_conv * (t_na_prev_k - t_prev[k])
            };
            explicit_flux[k] = one_m_theta * (l_in + l_out);
        }
        return Ok(Some(cond_prev));
    }
    Ok(None)
}

/// Assembles the theta-method transient radial conduction tridiagonal system into `ws.{a,b,c,d}`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal transient tridiagonal matrix assembly workspace helper"
)]
fn assemble_transient_pin_tridiagonal(
    mesh: &RadialMesh,
    t_prev: &[f64],
    t_cur: &[f64],
    q_prev_w_m3: &[f64],
    q_next_w_m3: &[f64],
    explicit_flux: &[f64],
    g_face: &[f64],
    cond_next: &PinScalarConductances,
    t_na_next_k: f64,
    dt_s: f64,
    theta: f64,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    ws: &mut PinSteadyWorkspace,
    config: &PinSolverConfig,
) -> Result<(), ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    let one_m_theta = 1.0 - theta;
    for k in 0..nr {
        // For Crank-Nicolson (theta == 0.5), evaluate thermal capacitance at step midpoint.
        let t_cap = if (theta - 0.5).abs() < 1.0e-12 {
            f64::midpoint(t_prev[k], t_cur[k])
        } else {
            t_cur[k]
        };
        let cap_k = if k < nf {
            fuel.rho_kg_m3
                * fuel.specific_heat(fuel_property_t(t_cap, config))?
                * mesh.area[k]
                / dt_s
        } else {
            clad.rho_kg_m3 * clad.specific_heat(t_cap)? * mesh.area[k] / dt_s
        };
        let g_in = if k == 0 { 0.0 } else { theta * g_face[k - 1] };
        let g_out = if k + 1 < nr { theta * g_face[k] } else { 0.0 };
        let g_wall = if k + 1 == nr {
            theta * cond_next.g_conv
        } else {
            0.0
        };
        ws.a[k] = -g_in;
        ws.c[k] = -g_out;
        ws.b[k] = cap_k + g_in + g_out + g_wall;
        let src_k =
            mesh.area[k] * (theta * q_next_w_m3[k] + one_m_theta * q_prev_w_m3[k]);
        ws.d[k] = cap_k * t_prev[k] + src_k + explicit_flux[k] + g_wall * t_na_next_k;
    }
    Ok(())
}

/// Computes linearized wall-heat sensitivity `-d(q'_wall)/d(T_Na)` `[W/(m*K)]` from the
/// last row of the Thomas forward elimination stored in `ws.cp_ws[nr - 2]`.
fn compute_dq_wall_dt_na(
    ws: &PinSteadyWorkspace,
    nr: usize,
    theta: f64,
    g_conv: f64,
) -> f64 {
    // Forward sweep yields effective outer diagonal b'_{nr-1}; differentiating
    // q'_wall = G_conv * (T_{nr-1} - T_Na) w.r.t. T_Na gives G_conv * (1 - theta*G_conv/b').
    let b_prime_last = ws.b[nr - 1] - ws.a[nr - 1] * ws.cp_ws[nr - 2];
    let dt_outer_d_tna = if b_prime_last > 0.0 {
        (theta * g_conv / b_prime_last).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (g_conv * (1.0 - dt_outer_d_tna)).clamp(0.0, g_conv)
}

/// Implicit transient pin step accepting explicit per-shell source terms `q_prev` and `q_next` `[W/m^3]`.
///
/// # Errors
/// Returns `ThError::InvalidInput`, `ThError::MeltAlarm`, or `ThError::NonConverged` on invalid input,
/// temperature limit violation, or failed Picard convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "transient shell-source pin solver requires previous state, endpoints for shell power and coolant BC, dt, material specs, and config"
)]
pub fn solve_pin_step_shell_sources(
    mesh: &RadialMesh,
    t_prev: &[f64],
    q_prev_w_m3: &[f64],
    q_next_w_m3: &[f64],
    t_na_prev_k: f64,
    t_na_next_k: f64,
    h_conv_prev_w_m2k: f64,
    h_conv_next_w_m2k: f64,
    dt_s: f64,
    fuel: &MoxFuelSpec,
    clad: &Clad316TiSpec,
    gap: &GapModel,
    config: &PinSolverConfig,
) -> Result<PinSolution, ThError> {
    let nr = mesh.geom.n_radial();
    if t_prev.len() != nr
        || q_prev_w_m3.len() != nr
        || q_next_w_m3.len() != nr
        || t_prev.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || q_prev_w_m3.iter().any(|v| !v.is_finite())
        || q_next_w_m3.iter().any(|v| !v.is_finite())
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !config.theta.is_finite()
        || config.theta <= 0.0
        || config.theta > 1.0
        || !t_na_prev_k.is_finite()
        || !t_na_next_k.is_finite()
        || h_conv_prev_w_m2k <= 0.0
        || h_conv_next_w_m2k <= 0.0
    {
        return Err(ThError::InvalidInput(
            "invalid pin transient inputs, dt, theta, or coolant boundary condition"
                .to_string(),
        ));
    }
    if config.max_picard_iters == 0 {
        return Err(ThError::NonConverged(
            "pin transient Picard performed zero iterations".to_string(),
        ));
    }

    PIN_STEP_SCRATCH.with_borrow_mut(|scratch| {
        pin_step_picard(
            mesh,
            (t_prev, q_prev_w_m3, q_next_w_m3),
            (
                t_na_prev_k,
                t_na_next_k,
                h_conv_prev_w_m2k,
                h_conv_next_w_m2k,
            ),
            dt_s,
            (fuel, clad, gap),
            config,
            scratch,
        )
    })
}

/// Evaluates or reuses the initial-iterate conductances for a transient pin step.
fn init_pin_step_conductances(
    cond_prev: Option<PinScalarConductances>,
    mesh: &RadialMesh,
    t_cur: &[f64],
    mats: (&PreparedFuelK<'_>, &Clad316TiSpec, &GapModel),
    h_conv_next_w_m2k: f64,
    (ws, g_face_cur): (&mut PinSteadyWorkspace, &mut [f64]),
    config: &PinSolverConfig,
) -> Result<PinScalarConductances, ThError> {
    let nr = mesh.geom.n_radial();
    let (fuel_k, clad, gap) = mats;
    match cond_prev {
        Some(c) => {
            g_face_cur.copy_from_slice(&ws.g_face);
            Ok(PinScalarConductances {
                g_conv: conv_conductance(mesh, h_conv_next_w_m2k, ws.k_shell[nr - 1]),
                ..c
            })
        }
        None => evaluate_conductances_into(
            mesh,
            t_cur,
            fuel_k,
            clad,
            gap,
            h_conv_next_w_m2k,
            &mut ws.k_shell,
            g_face_cur,
            config,
        ),
    }
}

/// Picard loop of [`solve_pin_step_shell_sources`] on validated inputs.
fn pin_step_picard(
    mesh: &RadialMesh,
    (t_prev, q_prev_w_m3, q_next_w_m3): (&[f64], &[f64], &[f64]),
    (t_na_prev_k, t_na_next_k, h_conv_prev_w_m2k, h_conv_next_w_m2k): (
        f64,
        f64,
        f64,
        f64,
    ),
    dt_s: f64,
    (fuel, clad, gap): (&MoxFuelSpec, &Clad316TiSpec, &GapModel),
    config: &PinSolverConfig,
    scratch: &mut PinStepScratch,
) -> Result<PinSolution, ThError> {
    let nr = mesh.geom.n_radial();
    let nf = mesh.geom.n_fuel;
    let ws = scratch
        .ws
        .get_or_insert_with(|| PinSteadyWorkspace::new(nr));
    ws.resize(nr);
    scratch.explicit_flux.resize(nr, 0.0);
    scratch.g_face_cur.resize(nr.saturating_sub(1), 0.0);
    let (explicit_flux, g_face_cur) =
        (&mut scratch.explicit_flux, &mut scratch.g_face_cur);
    let fuel_k = PreparedFuelK::prepare(
        fuel,
        config.use_mox_k_chebyshev,
        &mut scratch.cheb_cache,
    )?;
    let theta = config.theta;
    let cond_prev = compute_explicit_pin_flux(
        mesh,
        t_prev,
        (t_na_prev_k, h_conv_prev_w_m2k),
        1.0 - theta,
        (&fuel_k, clad, gap),
        ws,
        explicit_flux,
        config,
    )?;

    let mut t_cur = t_prev.to_vec();
    let (mut iters_done, mut prev_diff, mut converged) = (0, f64::INFINITY, false);
    let t_sol_fuel = config
        .check_melt
        .then(|| fuel.solidus_temp())
        .transpose()?
        .map(atome_data::Kelvin::get);
    check_shell_melt(&t_cur, nf, t_sol_fuel, clad.solidus_k)?;
    // The first iterate is `t_prev`, whose conductivities, gap and face conductances the explicit
    // flux just evaluated: only the coolant-side `G_conv` depends on the (next) `h_conv`.
    let mut cond_next = init_pin_step_conductances(
        cond_prev,
        mesh,
        &t_cur,
        (&fuel_k, clad, gap),
        h_conv_next_w_m2k,
        (ws, g_face_cur),
        config,
    )?;

    for iter in 0..config.max_picard_iters {
        iters_done = iter + 1;
        assemble_transient_pin_tridiagonal(
            mesh,
            t_prev,
            &t_cur,
            q_prev_w_m3,
            q_next_w_m3,
            explicit_flux,
            g_face_cur,
            &cond_next,
            t_na_next_k,
            dt_s,
            theta,
            fuel,
            clad,
            ws,
            config,
        )?;

        solve_tdma_f64(
            &ws.a,
            &ws.b,
            &ws.c,
            &ws.d,
            &mut ws.t_next,
            &mut ws.cp_ws,
            &mut ws.dp_ws,
        )?;
        let (max_diff, t_max) = picard_update_norms(&t_cur, &ws.t_next);
        t_cur.copy_from_slice(&ws.t_next);
        check_shell_melt(&t_cur, nf, t_sol_fuel, clad.solidus_k)?;
        cond_next = evaluate_conductances_into(
            mesh,
            &t_cur,
            &fuel_k,
            clad,
            gap,
            h_conv_next_w_m2k,
            &mut ws.k_shell,
            g_face_cur,
            config,
        )?;
        if picard_stop(max_diff, prev_diff, config.picard_tol_k, nr, t_max) {
            converged = true;
            break;
        }
        prev_diff = max_diff;
    }

    if !converged {
        return Err(ThError::NonConverged(format!(
            "pin transient Picard did not converge in {} iters (last diff={prev_diff:.3e} K)",
            config.max_picard_iters
        )));
    }
    let dq_wall = compute_dq_wall_dt_na(ws, nr, theta, cond_next.g_conv);
    summarize_pin_solution(
        mesh,
        t_cur,
        &cond_next,
        t_na_next_k,
        h_conv_next_w_m2k,
        dq_wall,
        iters_done,
        fuel,
        clad,
        config.check_melt,
    )
}
