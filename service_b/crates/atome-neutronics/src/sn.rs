// SPDX-License-Identifier: MIT

//! 3D Extruded Hexagonal/Trigonal `DGFEM-P1` Discrete Ordinates (`S_N`) Transport Solver
//! with full `P_0..P_3` anisotropic scattering and `odCMFD` nonlinear acceleration.
//!
//! Operates directly on [`atome_mesh::HexZMesh`] (`Hex1` 6-sided and `Tri(k)` 3-sided prisms)
//! with linear discontinuous finite-element spatial basis `(1, (x-xc)/s, (y-yc)/s, 2(z-zc)/hz)`
//! (`4` DOFs per cell), acyclic topological sweeps per discrete ordinate, and exact neutron-balance
//! multigroup + 1G Wielandt CMFD acceleration.

use crate::NeutronicsError;
use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::PI;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_kernel::csr::csr_row_range;
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine, HexZMesh};
use rayon::prelude::*;

use crate::krylov::{PrecondKind, ScalarPrecond, dot, p1_matvec};
use crate::sp3::MeshSparsityPattern;

// Public configuration, quadrature, scattering, and solution types

// - enumerations section                                                             - //

/// Angular quadrature specification for 3D `S_N` transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnQuadrature {
    /// Standard level-symmetric `LQ_N` set (`order` in `{2, 4, 6, 8}`, `N*(N+2)` angles).
    LevelSymmetric(usize),
    /// Product Gauss-Legendre in polar cosine `xi` (`2 * n_polar_half` polar levels) times
    /// staggered uniform azimuthal angles `phi_k = (k + 0.5) * 2*pi / n_azim`.
    /// When `n_azim % 6 == 0`, exact `60°` / `120°` hexagonal symmetry is preserved and no
    /// direction aligns with triangle/hex edge normals.
    ChebyshevLegendre {
        /// Polar cosine levels per hemisphere (`>= 1`; total polar levels = `2 * n_polar_half`).
        n_polar_half: usize,
        /// Total azimuthal angles around `[0, 2*pi)` (`>= 4`).
        n_azim: usize,
    },
}

/// Legendre scattering expansion order in `S_N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnScatterOrder {
    /// Isotropic (`l = 0`) using transport-corrected `Sigma_tr` and adjusted self-scatter.
    P0Transport,
    /// Full `P_0` + `P_1` scattering moments (`4` spherical harmonics) with un-approximated `Sigma_t`.
    P1,
    /// Full `P_0..P_3` scattering moments (`16` spherical harmonics) with un-approximated `Sigma_t`.
    P3,
}

impl SnScatterOrder {
    // constants
    /// Maximum Legendre degree `L`.
    #[must_use]
    pub const fn max_l(self) -> usize {
        match self {
            Self::P0Transport => 0,
            Self::P1 => 1,
            Self::P3 => 3,
        }
    }

    /// Number of real spherical harmonic components `(L + 1)^2`.
    #[must_use]
    pub const fn n_moments(self) -> usize {
        let lp1 = self.max_l() + 1;
        lp1 * lp1
    }
}

// - structures section                                                               - //

/// Material-deduplicated anisotropic Legendre scattering matrices `Sigma_{s,l}(g' -> g)`
/// stored WITHOUT the `(2l + 1)` prefactor (matching `OpenMC` `LegendreFilter` and `NJOY` `GENDF`).
#[derive(Clone, Debug)]
pub struct SnAnisoScatter {
    /// Number of energy groups `G`.
    pub n_groups: usize,
    /// Highest Legendre order stored (`>= 0`).
    pub l_max: usize,
    /// Unique material index for each mesh cell (`len == n_cells`).
    pub cell_mat: Vec<u32>,
    /// Per-material flat matrices `mats[mat][l][dst * n_groups + src]`.
    pub mats: Vec<Vec<Vec<f64>>>,
}

impl SnAnisoScatter {
    // constructors
    /// Builds deduplicated anisotropic scattering tables from per-region `s_l` matrices.
    /// `region_s_l[r][l]` is a dense `ng * ng` row-major matrix (`[dst * ng + src]`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on region/matrix shape errors.
    pub fn from_region_tables(
        cell_regions: &[usize],
        region_s_l: &BTreeMap<usize, Vec<Vec<f64>>>,
        ng: usize,
        l_max: usize,
    ) -> Result<Self, NeutronicsError> {
        let n_cells = cell_regions.len();
        let n_sq = ng.checked_mul(ng).ok_or_else(|| {
            NeutronicsError::InvalidInput("SnAnisoScatter ng^2 overflow".to_string())
        })?;
        let mut reg_to_mat: BTreeMap<usize, u32> = BTreeMap::new();
        let mut cell_mat = Vec::with_capacity(n_cells);
        let mut mats = Vec::new();
        for &r in cell_regions {
            if let Some(&mid) = reg_to_mat.get(&r) {
                cell_mat.push(mid);
                continue;
            }
            let src_tables = region_s_l.get(&r).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "missing SnAnisoScatter entry for region {r}"
                ))
            })?;
            let mut mat_tables = Vec::with_capacity(l_max + 1);
            for l in 0..=l_max {
                let tbl = if l < src_tables.len() {
                    if src_tables[l].len() != n_sq {
                        return Err(NeutronicsError::InvalidInput(format!(
                            "region {r} s_{l} len {} != {n_sq}",
                            src_tables[l].len()
                        )));
                    }
                    if src_tables[l].iter().any(|v| !v.is_finite()) {
                        return Err(NeutronicsError::InvalidInput(format!(
                            "region {r} s_{l} contains non-finite entry"
                        )));
                    }
                    src_tables[l].clone()
                } else {
                    vec![0.0_f64; n_sq]
                };
                mat_tables.push(tbl);
            }
            let mid = usize_to_u32(mats.len())?;
            mats.push(mat_tables);
            reg_to_mat.insert(r, mid);
            cell_mat.push(mid);
        }
        Ok(Self {
            n_groups: ng,
            l_max,
            cell_mat,
            mats,
        })
    }
}

/// Configuration of [`SnPrismSolver`].
#[derive(Clone, Debug)]
pub struct SnConfig {
    /// Angular quadrature rule.
    pub quadrature: SnQuadrature,
    /// Legendre scattering expansion order.
    pub scatter_order: SnScatterOrder,
    /// Enable multigroup + 1G Wielandt `odCMFD` nonlinear acceleration (`false` = unaccelerated PI).
    pub use_cmfd: bool,
    /// Number of full-core `S_N` sweeps per outer iteration (`>= 1`).
    pub sweeps_per_outer: usize,
    /// Maximum outer eigenvalue iterations.
    pub max_outer: usize,
    /// Damping factor applied to CMFD face `D_hat` updates in `(0, 1]`.
    pub d_hat_damping: f64,
    /// Dimensionless `odCMFD` artificial diffusion stabilization (`>= 0`, typically `0.25`).
    pub od_cmfd_theta: f64,
    /// Emit per-outer convergence and timing diagnostics to `stderr`.
    pub verbose: bool,
}

impl Default for SnConfig {
    // required functions
    fn default() -> Self {
        Self {
            quadrature: SnQuadrature::ChebyshevLegendre {
                n_polar_half: 2,
                n_azim: 12,
            },
            scatter_order: SnScatterOrder::P3,
            use_cmfd: true,
            sweeps_per_outer: 2,
            max_outer: 80,
            d_hat_damping: 0.85,
            od_cmfd_theta: 0.25,
            verbose: false,
        }
    }
}

/// Converged `S_N` eigenvalue solution and cell/face balance diagnostics.
#[derive(Clone, Debug)]
pub struct SnEigenSolution {
    /// Effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Cell-averaged scalar flux `[cell * n_groups + g]`.
    pub phi0: Vec<f64>,
    /// Area-integrated net current per mesh face `[face * n_groups + g]` (owner -> neighbor / outward).
    pub face_j0: Vec<f64>,
    /// Total boundary leakage normalized consistently with `phi0`.
    pub leakage_total: f64,
    /// Number of outer iterations completed.
    pub outer_iters: usize,
    /// Total transport sweeps completed.
    pub total_sweeps: usize,
    /// Whether `k_tol`, `flux_tol`, and `fiss_tol` all passed.
    pub converged: bool,
}

/// 3D `DGFEM-P1` discrete ordinates transport solver for extruded `HexZMesh`.
#[derive(Clone, Debug)]
pub struct SnPrismSolver {
    /// Solver configuration.
    pub config: SnConfig,
}

impl SnPrismSolver {
    // constants
    /// Creates a new `S_N` prism solver.
    #[must_use]
    pub const fn new(config: SnConfig) -> Self {
        Self { config }
    }

    // functions
    /// Solves the 3D multigroup `k`-eigenvalue transport problem on `mesh` with macro XS `xs`
    /// and optional higher-order scattering `aniso`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid geometry, cyclic BCs (e.g. periodic `sector_120`),
    /// missing required anisotropic tables, or non-converged linear solves.
    pub fn solve_eigenvalue(
        &self,
        mesh: &HexZMesh,
        xs: &MacroXsField,
        aniso: Option<&SnAnisoScatter>,
        tol: &EigenTol,
    ) -> Result<SnEigenSolution, NeutronicsError> {
        self.solve_eigenvalue_with_guess(mesh, xs, aniso, tol, None)
    }

    /// Solves the 3D multigroup `k`-eigenvalue transport problem starting from an optional
    /// `(phi0, keff)` warm start (`phi0` length `n_cells * n_groups`, `keff > 0`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid geometry, cyclic BCs (e.g. periodic `sector_120`),
    /// missing required anisotropic tables, or non-converged linear solves.
    pub fn solve_eigenvalue_with_guess(
        &self,
        mesh: &HexZMesh,
        xs: &MacroXsField,
        aniso: Option<&SnAnisoScatter>,
        tol: &EigenTol,
        init_guess: Option<(&[f64], f64)>,
    ) -> Result<SnEigenSolution, NeutronicsError> {
        let _span = tracing::debug_span!(
            "sn_solve_eigenvalue",
            cells = mesh.num_cells(),
            groups = xs.n_groups
        )
        .entered();
        let state = SnProblem::build(mesh, xs, aniso, &self.config)?;
        let (sol, _, _) = state.solve_impl(tol, init_guess, false)?;
        Ok(sol)
    }

    /// Solves the 3D multigroup `k`-eigenvalue transport problem and also returns the
    /// converged cell-averaged angular flux `psi[cell * n_angles * ng + ang * ng + g]`
    /// and quadrature angles for opt-in `ATG-TT` compression diagnostics.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid geometry, cyclic BCs, missing anisotropic
    /// tables, or non-converged linear solves.
    pub fn solve_eigenvalue_with_angular_flux(
        &self,
        mesh: &HexZMesh,
        xs: &MacroXsField,
        aniso: Option<&SnAnisoScatter>,
        tol: &EigenTol,
    ) -> Result<(SnEigenSolution, Vec<f64>, Vec<DiscreteAngle>), NeutronicsError> {
        let state = SnProblem::build(mesh, xs, aniso, &self.config)?;
        let (sol, psi_opt, angles) = state.solve_impl(tol, None, true)?;
        let psi = psi_opt.ok_or_else(|| {
            NeutronicsError::InvalidInput("missing captured S_N angular flux".to_owned())
        })?;
        Ok((sol, psi, angles))
    }

    /// Solves the 3D multigroup `k`-eigenvalue transport problem and returns the exact
    /// full-rank [`SnEigenSolution`] alongside its certified `ATG-TT`
    /// [`crate::atg::SnCompressedAngularFlux`] (with automatic `0.85x` anti-bloat fallback).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on invalid geometry, cyclic BCs, missing anisotropic
    /// tables, non-converged linear solves, or invalid compression tolerance.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards solve parameters plus ATG-TT tolerance and weighting toggle"
    )]
    pub fn solve_eigenvalue_compressed(
        &self,
        mesh: &HexZMesh,
        xs: &MacroXsField,
        aniso: Option<&SnAnisoScatter>,
        tol: &EigenTol,
        init_guess: Option<(&[f64], f64)>,
        rel_eps: f64,
        importance_weighted: bool,
    ) -> Result<(SnEigenSolution, crate::atg::SnCompressedAngularFlux), NeutronicsError>
    {
        let state = SnProblem::build(mesh, xs, aniso, &self.config)?;
        let (sol, psi_opt, angles) = state.solve_impl(tol, init_guess, true)?;
        let psi = psi_opt.ok_or_else(|| {
            NeutronicsError::InvalidInput("missing captured S_N angular flux".to_owned())
        })?;
        let compressed = crate::atg::compress_sn_angular_flux_atg(
            mesh,
            xs,
            &sol,
            &psi,
            &angles,
            rel_eps,
            importance_weighted,
        )?;
        Ok((sol, compressed))
    }
}

// Discrete ordinates quadrature & Schmidt semi-normalized real spherical harmonics

/// One discrete ordinate angle with precomputed real spherical harmonics up to `l = 3` (`16`).
#[derive(Clone, Copy, Debug)]
pub struct DiscreteAngle {
    /// Direction cosines `(Omega_x, Omega_y, Omega_z)` on `S^2`.
    pub dir: [f64; 3],
    /// Normalized quadrature weight (`sum w == 1.0`).
    pub weight: f64,
    /// Schmidt semi-normalized real spherical harmonics `R_{l,m}(Omega)` (`0..16`).
    pub sh: [f64; 16],
}

// - functions section                                                                - //

/// Evaluates all `16` Schmidt semi-normalized real spherical harmonics `R_{l,m}(Omega)`
/// for `l = 0..=3` such that `sum_{m} R_{l,m}(a) R_{l,m}(b) = P_l(a . b)` identically.
#[must_use]
pub fn eval_real_sh(dir: [f64; 3]) -> [f64; 16] {
    let [mu, eta, xi] = dir;
    let r2 = mu * mu - eta * eta;
    let sq3 = 3.0_f64.sqrt();
    let sq6_4 = 6.0_f64.sqrt() * 0.25;
    let sq15 = 15.0_f64.sqrt();
    let sq10_4 = 10.0_f64.sqrt() * 0.25;
    [
        // l = 0 (index 0)
        1.0,
        // l = 1 (indices 1..4)
        xi,
        mu,
        eta,
        // l = 2 (indices 4..9)
        0.5 * (3.0 * xi * xi - 1.0),
        sq3 * mu * xi,
        sq3 * eta * xi,
        0.5 * sq3 * r2,
        sq3 * mu * eta,
        // l = 3 (indices 9..16)
        0.5 * xi * (5.0 * xi * xi - 3.0),
        sq6_4 * (5.0 * xi * xi - 1.0) * mu,
        sq6_4 * (5.0 * xi * xi - 1.0) * eta,
        0.5 * sq15 * xi * r2,
        sq15 * xi * mu * eta,
        sq10_4 * mu * (mu * mu - 3.0 * eta * eta),
        sq10_4 * eta * (3.0 * mu * mu - eta * eta),
    ]
}

// - constants section                                                                - //

/// Returns the spherical-harmonic degree `l` (`0..=3`) for packed real-SH index `idx` (`0..16`).
const fn moment_degree(idx: usize) -> usize {
    if idx == 0 {
        0
    } else if idx < 4 {
        1
    } else if idx < 9 {
        2
    } else {
        3
    }
}

// - functions section                                                                - //

/// Computes `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` via Newton-Raphson.
fn gauss_legendre_nodes(n: usize) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    if n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "Gauss-Legendre order must be >= 1".to_string(),
        ));
    }
    let nf = usize_to_f64(n);
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);
    for i in 0..m {
        let mut x = (PI * (usize_to_f64(i) + 0.75) / (nf + 0.5)).cos();
        let mut dp = 0.0_f64;
        for _ in 0..32 {
            let mut p0 = 0.0_f64;
            let mut p1 = 1.0_f64;
            for k in 1..=n {
                let kf = usize_to_f64(k);
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1.0e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = -x;
        nodes[n - 1 - i] = x;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    Ok((nodes, weights))
}

/// Mirrors positive-octant direction/weight pairs across all 8 octants and evaluates real `SH`.
fn push_octant_all_signs(
    angles: &mut Vec<DiscreteAngle>,
    pos_octant: &[([f64; 3], f64)],
) {
    const SIGNS: [f64; 2] = [1.0, -1.0];
    for &(d, w) in pos_octant {
        for sx in SIGNS {
            for sy in SIGNS {
                for sz in SIGNS {
                    let dir = [sx * d[0], sy * d[1], sz * d[2]];
                    angles.push(DiscreteAngle {
                        dir,
                        weight: w,
                        sh: eval_real_sh(dir),
                    });
                }
            }
        }
    }
}

/// Builds a symmetric level-symmetric `LQ_N` (`N` in `{2, 4, 6, 8, 12, 16}`) discrete-ordinates set.
fn build_lqn_quadrature(order: usize) -> Result<Vec<DiscreteAngle>, NeutronicsError> {
    let mut oct = Vec::new();
    match order {
        2 => {
            let m = 1.0 / 3.0_f64.sqrt();
            oct.push(([m, m, m], 0.125));
        }
        4 => {
            let m1 = ((4.0 - 6.4_f64.sqrt()) / 12.0).sqrt();
            let m2 = (1.0 - 2.0 * m1 * m1).sqrt();
            let w = 1.0 / 24.0;
            for p in [[m1, m1, m2], [m1, m2, m1], [m2, m1, m1]] {
                oct.push((p, w));
            }
        }
        6 => {
            let m1_sq = 0.071_094_46_f64;
            let delta = (1.0 - 3.0 * m1_sq) * 0.5;
            let m2_sq = m1_sq + delta;
            let m3_sq = m1_sq + 2.0 * delta;
            let (m1, m2, m3) = (m1_sq.sqrt(), m2_sq.sqrt(), m3_sq.sqrt());
            let a11 = 3.0;
            let a12 = 3.0;
            let a21 = 3.0 * (2.0 * m1_sq * m1_sq + m3_sq * m3_sq);
            let a22 = 3.0 * (m1_sq * m1_sq + 2.0 * m2_sq * m2_sq);
            let det = a11 * a22 - a12 * a21;
            let wa = (0.125 * a22 - a12 * 0.075) / det;
            let wb = (a11 * 0.075 - 0.125 * a21) / det;
            for p in [[m1, m1, m3], [m1, m3, m1], [m3, m1, m1]] {
                oct.push((p, wa));
            }
            for p in [[m1, m2, m2], [m2, m1, m2], [m2, m2, m1]] {
                oct.push((p, wb));
            }
        }
        8 => {
            let m1_sq = 1.0_f64 / 21.0;
            let m2_sq = 7.0_f64 / 21.0;
            let m3_sq = 13.0_f64 / 21.0;
            let m4_sq = 19.0_f64 / 21.0;
            let (m1, m2, m3, m4) =
                (m1_sq.sqrt(), m2_sq.sqrt(), m3_sq.sqrt(), m4_sq.sqrt());
            let s4 = |u: f64, v: f64, w: f64| u * u + v * v + w * w;
            let s6 = |u: f64, v: f64, w: f64| u * u * u + v * v * v + w * w * w;
            let mat = [
                [3.0, 6.0, 1.0],
                [
                    3.0 * s4(m1_sq, m1_sq, m4_sq),
                    6.0 * s4(m1_sq, m2_sq, m3_sq),
                    s4(m2_sq, m2_sq, m2_sq),
                ],
                [
                    3.0 * s6(m1_sq, m1_sq, m4_sq),
                    6.0 * s6(m1_sq, m2_sq, m3_sq),
                    s6(m2_sq, m2_sq, m2_sq),
                ],
            ];
            let [w1, w2, w3] = solve_3x3(mat, [0.125, 0.075, 3.0 / 56.0])?;
            for p in [[m1, m1, m4], [m1, m4, m1], [m4, m1, m1]] {
                oct.push((p, w1));
            }
            for p in [
                [m1, m2, m3],
                [m1, m3, m2],
                [m2, m1, m3],
                [m2, m3, m1],
                [m3, m1, m2],
                [m3, m2, m1],
            ] {
                oct.push((p, w2));
            }
            oct.push(([m2, m2, m2], w3));
        }
        _ => {
            return Err(NeutronicsError::InvalidInput(format!(
                "unsupported LevelSymmetric S_N order {order} (supported: 2, 4, 6, 8)"
            )));
        }
    }
    let mut angles = Vec::with_capacity(oct.len() * 8);
    push_octant_all_signs(&mut angles, &oct);
    Ok(angles)
}

/// Builds the full discrete ordinate set for `quad`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid quadrature parameters.
pub fn build_quadrature(
    quad: SnQuadrature,
) -> Result<Vec<DiscreteAngle>, NeutronicsError> {
    let mut angles = match quad {
        SnQuadrature::LevelSymmetric(order) => build_lqn_quadrature(order)?,
        SnQuadrature::ChebyshevLegendre {
            n_polar_half,
            n_azim,
        } => {
            if n_polar_half == 0 || n_azim < 4 {
                return Err(NeutronicsError::InvalidInput(
                    "ChebyshevLegendre requires n_polar_half >= 1 and n_azim >= 4"
                        .to_string(),
                ));
            }
            let (xi_nodes, xi_weights) = gauss_legendre_nodes(2 * n_polar_half)?;
            let dphi = 2.0 * PI / usize_to_f64(n_azim);
            let inv_2nazim = 0.5 / usize_to_f64(n_azim);
            let mut list = Vec::with_capacity(2 * n_polar_half * n_azim);
            for (&xi, &w_xi) in xi_nodes.iter().zip(&xi_weights) {
                let sin_th = (1.0 - xi * xi).max(0.0).sqrt();
                for k in 0..n_azim {
                    let phi = (usize_to_f64(k) + 0.5) * dphi;
                    let dir = [sin_th * phi.cos(), sin_th * phi.sin(), xi];
                    list.push(DiscreteAngle {
                        dir,
                        weight: w_xi * inv_2nazim,
                        sh: eval_real_sh(dir),
                    });
                }
            }
            list
        }
    };
    let w_sum: f64 = angles.iter().map(|a| a.weight).sum();
    if !w_sum.is_finite() || w_sum <= 0.0 || angles.iter().any(|a| a.weight <= 0.0) {
        return Err(NeutronicsError::InvalidInput(
            "quadrature produced non-positive weights".to_string(),
        ));
    }
    let inv_w = 1.0 / w_sum;
    for a in &mut angles {
        a.weight *= inv_w;
    }
    let weights: Vec<f64> = angles.iter().map(|a| a.weight).collect();
    let mu: Vec<f64> = angles.iter().map(|a| a.dir[0]).collect();
    let eta: Vec<f64> = angles.iter().map(|a| a.dir[1]).collect();
    let xi: Vec<f64> = angles.iter().map(|a| a.dir[2]).collect();
    atome_kernel::transport::validate_sn_quadrature_f64(
        &weights, &mu, &eta, &xi, 1.0, 1.0e-12,
    )?;
    Ok(angles)
}

/// Solves a `3x3` dense system by Gaussian elimination with partial pivoting (errors if singular).
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], NeutronicsError> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_v {
                max_v = row[col].abs();
                piv = r;
            }
        }
        if max_v <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "singular 3x3 quadrature".into(),
            ));
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] * inv;
            let (top, bot) = a.split_at_mut(r);
            for (dst, &src) in bot[0][col..3].iter_mut().zip(&top[col][col..3]) {
                *dst -= f * src;
            }
            b[r] -= f * b[col];
        }
    }
    let x2 = b[2] / a[2][2];
    let x1 = (b[1] - a[1][2] * x2) / a[1][1];
    let x0 = (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0];
    Ok([x0, x1, x2])
}

// 2D Polygon + 3D Extruded Prism Geometry & DAG Sweeping Order

// - structures section                                                               - //

/// Precomputed 2D polygon edge geometry in centroid-centered coordinates normalized by `sqrt(area)`.
#[derive(Clone, Copy, Debug)]
struct CellSide2d {
    face2d: u32,
    length_cm: f64,
    normal: [f64; 2],
    p0_loc: [f64; 2],
    delta_loc: [f64; 2],
    is_boundary: bool,
}

/// Precomputed 2D cell area `[cm^2]`, scale `sqrt(area)` `[cm]`, dimensionless second moments, and sides.
#[derive(Clone, Debug)]
struct Cell2dGeom {
    area_cm2: f64,
    scale_s: f64,
    ixx: f64,
    ixy: f64,
    iyy: f64,
    sides: Vec<CellSide2d>,
}

/// Topological owner/neighbor record, unit owner normal, and length `[cm]` for one 2D lateral edge.
#[derive(Clone, Copy, Debug)]
struct LatFace2dTopo {
    owner: usize,
    neighbor: Option<usize>,
    n_own: [f64; 2],
    length_cm: f64,
}

/// Cached 2D base-layer geometry and `(iz, face2d) -> 3D face` lookup tables for extruded prisms.
struct Geom2dCache {
    n2d: usize,
    cells: Vec<Cell2dGeom>,
    lat_faces: Vec<LatFace2dTopo>,
    /// Map `(iz, f2d) -> 3D face index in mesh.faces()` for exact `face_j0` extraction.
    lat_face_3d_idx: Vec<usize>,
    /// Map `(iz_face, c2d) -> 3D axial face index in mesh.faces()` (`iz_face in 0..=nz`).
    ax_face_3d_idx: Vec<usize>,
}

// - functions section                                                                - //

/// Computes polygon area `[cm^2]` and dimensionless second moments `(I_xx, I_xy, I_yy)` by
/// midpoint quadrature over centroid-fan sub-triangles (exact for quadratic polynomials).
fn polygon_second_moments(
    c2: [f64; 2],
    s: f64,
    verts: &[[f64; 2]],
) -> Result<(f64, f64, f64, f64), NeutronicsError> {
    let m = verts.len();
    let inv_s = 1.0 / s;
    let mut area_sum = 0.0_f64;
    let (mut ixx, mut ixy, mut iyy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..m {
        let va = verts[k];
        let vb = verts[(k + 1) % m];
        let det = (va[0] - c2[0]) * (vb[1] - c2[1]) - (va[1] - c2[1]) * (vb[0] - c2[0]);
        let tri_a = 0.5 * det.abs();
        area_sum += tri_a;
        let m1 = [f64::midpoint(c2[0], va[0]), f64::midpoint(c2[1], va[1])];
        let m2 = [f64::midpoint(va[0], vb[0]), f64::midpoint(va[1], vb[1])];
        let m3 = [f64::midpoint(vb[0], c2[0]), f64::midpoint(vb[1], c2[1])];
        let w = tri_a / 3.0;
        for pt in [m1, m2, m3] {
            let lx = (pt[0] - c2[0]) * inv_s;
            let ly = (pt[1] - c2[1]) * inv_s;
            ixx += w * lx * lx;
            ixy += w * lx * ly;
            iyy += w * ly * ly;
        }
    }
    if area_sum <= 0.0 || !area_sum.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "degenerate 2D polygon cell in HexZMesh".to_string(),
        ));
    }
    Ok((area_sum, ixx, ixy, iyy))
}

/// Builds an undirected sorted-vertex-pair `(u, v) -> 2D face index` map over `base`.
fn map_edges_2d(
    base: &atome_mesh::Hex2dMesh,
) -> Result<BTreeMap<(usize, usize), usize>, NeutronicsError> {
    let pts = base.points_2d();
    let vpc = base.verts_per_cell();
    let cell_verts = base.cell_vertices();
    let mut edge_to_f2d: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (f_idx, f) in base.faces().iter().enumerate() {
        if let FaceKind::Boundary(bc) = &f.kind {
            match bc {
                BoundaryCond::DirichletZero | BoundaryCond::Vacuum => {}
                BoundaryCond::Albedo(a) if a.iter().all(|&v| v == 0.0) => {}
                _ => {
                    return Err(NeutronicsError::InvalidInput(
                        "SnPrismSolver only supports vacuum (DirichletZero / Albedo(0)) BCs"
                            .to_string(),
                    ));
                }
            }
        }
        let owner = f.owner;
        let ov = &cell_verts[owner * vpc..(owner + 1) * vpc];
        let mut matched_key = None;
        for e in 0..vpc {
            let ua = u32_to_usize(ov[e]);
            let vb = u32_to_usize(ov[(e + 1) % vpc]);
            let mid_x = f64::midpoint(pts[ua][0], pts[vb][0]);
            let mid_y = f64::midpoint(pts[ua][1], pts[vb][1]);
            if (mid_x - f.center_cm[0]).hypot(mid_y - f.center_cm[1]) < 1.0e-8 {
                let key = if ua < vb { (ua, vb) } else { (vb, ua) };
                matched_key = Some(key);
                break;
            }
        }
        let key = matched_key.ok_or_else(|| {
            NeutronicsError::InvalidInput(format!(
                "failed to match 2D face {f_idx} center to owner {owner} polygon edge"
            ))
        })?;
        edge_to_f2d.insert(key, f_idx);
    }
    Ok(edge_to_f2d)
}

fn index_faces_3d(
    mesh: &HexZMesh,
    n2d: usize,
    nf2: usize,
) -> Result<(Vec<usize>, Vec<usize>), NeutronicsError> {
    let nz = mesh.nz();
    let mut lat_face_3d_idx = vec![usize::MAX; nz * nf2];
    let mut ax_face_3d_idx = vec![usize::MAX; (nz + 1) * n2d];
    let lat_total = nz * nf2;
    let c3_all = mesh.cell_centroids();
    for (f3_idx, f3) in mesh.faces().iter().enumerate() {
        let iz = f3.owner / n2d;
        let c2d = f3.owner % n2d;
        let dz_vec = f3.center_cm[2] - c3_all[f3.owner][2];
        if dz_vec.abs() > 1.0e-9 && f3_idx >= lat_total {
            let ax_plane = if dz_vec < 0.0 { iz } else { iz + 1 };
            ax_face_3d_idx[ax_plane * n2d + c2d] = f3_idx;
        } else if f3_idx < lat_total {
            lat_face_3d_idx[f3_idx] = f3_idx;
        }
    }
    if lat_face_3d_idx.contains(&usize::MAX) || ax_face_3d_idx.contains(&usize::MAX) {
        return Err(NeutronicsError::InvalidInput(
            "failed to index all 3D lateral/axial faces of HexZMesh".to_string(),
        ));
    }
    Ok((lat_face_3d_idx, ax_face_3d_idx))
}

/// Extracts 2D polygon geometry, unit outward normals, and 3D face index maps from `mesh`.
fn build_geom_2d_cache(mesh: &HexZMesh) -> Result<Geom2dCache, NeutronicsError> {
    let base = mesh.base_2d();
    let n2d = base.num_cells();
    let pts = base.points_2d();
    let vpc = base.verts_per_cell();
    let cell_verts = base.cell_vertices();
    let c2_list = base.cell_centroids();
    let f2d_list = base.faces();
    let nf2 = f2d_list.len();

    let edge_to_f2d = map_edges_2d(base)?;
    let mut cells = Vec::with_capacity(n2d);
    let mut lat_faces = vec![
        LatFace2dTopo {
            owner: 0,
            neighbor: None,
            n_own: [1.0, 0.0],
            length_cm: 0.0,
        };
        nf2
    ];
    for c in 0..n2d {
        let c2 = [c2_list[c][0], c2_list[c][1]];
        let verts: Vec<[f64; 2]> = cell_verts[c * vpc..(c + 1) * vpc]
            .iter()
            .map(|&v| pts[u32_to_usize(v)])
            .collect();
        let area_mesh = base.cell_volumes()[c];
        let s = area_mesh.sqrt();
        let (area_poly, ixx, ixy, iyy) = polygon_second_moments(c2, s, &verts)?;
        if (area_poly - area_mesh).abs() > 1.0e-7 * area_mesh {
            return Err(NeutronicsError::InvalidInput(format!(
                "2D cell {c} area mismatch ({area_poly} vs {area_mesh})"
            )));
        }
        let inv_s = 1.0 / s;
        let mut sides = Vec::with_capacity(vpc);
        for e in 0..vpc {
            let ua = u32_to_usize(cell_verts[c * vpc + e]);
            let vb = u32_to_usize(cell_verts[c * vpc + (e + 1) % vpc]);
            let (u_c, v_c) = if ua < vb { (ua, vb) } else { (vb, ua) };
            let f_idx = *edge_to_f2d.get(&(u_c, v_c)).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "unmapped polygon edge ({u_c}, {v_c})"
                ))
            })?;
            let (pu, pv) = (pts[u_c], pts[v_c]);
            let (ex, ey) = (pv[0] - pu[0], pv[1] - pu[1]);
            let len = ex.hypot(ey);
            let (mid_x, mid_y) =
                (f64::midpoint(pu[0], pv[0]), f64::midpoint(pu[1], pv[1]));
            let (mut nx, mut ny) = (-ey / len, ex / len);
            if nx * (mid_x - c2[0]) + ny * (mid_y - c2[1]) < 0.0 {
                nx = -nx;
                ny = -ny;
            }
            let p0_loc = [(mid_x - c2[0]) * inv_s, (mid_y - c2[1]) * inv_s];
            let delta_loc = [0.5 * ex * inv_s, 0.5 * ey * inv_s];
            let is_boundary = matches!(f2d_list[f_idx].kind, FaceKind::Boundary(_));
            if f2d_list[f_idx].owner == c {
                let neighbor = match f2d_list[f_idx].kind {
                    FaceKind::Interior { neighbor, .. } => Some(neighbor),
                    FaceKind::Boundary(_) => None,
                };
                lat_faces[f_idx] = LatFace2dTopo {
                    owner: c,
                    neighbor,
                    n_own: [nx, ny],
                    length_cm: len,
                };
            }
            sides.push(CellSide2d {
                face2d: usize_to_u32(f_idx)?,
                length_cm: len,
                normal: [nx, ny],
                p0_loc,
                delta_loc,
                is_boundary,
            });
        }
        cells.push(Cell2dGeom {
            area_cm2: area_mesh,
            scale_s: s,
            ixx,
            ixy,
            iyy,
            sides,
        });
    }
    let (lat_face_3d_idx, ax_face_3d_idx) = index_faces_3d(mesh, n2d, nf2)?;
    Ok(Geom2dCache {
        n2d,
        cells,
        lat_faces,
        lat_face_3d_idx,
        ax_face_3d_idx,
    })
}

/// Computes an acyclic Kahn topological sweep order of 2D cells for ordinate `(dx, dy)`.
fn build_2d_topo_order(
    geom: &Geom2dCache,
    dx: f64,
    dy: f64,
) -> Result<Vec<usize>, NeutronicsError> {
    let n2d = geom.n2d;
    let mut in_deg = vec![0_u32; n2d];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n2d];
    for lf in &geom.lat_faces {
        if let Some(nei) = lf.neighbor {
            let dot_val = dx * lf.n_own[0] + dy * lf.n_own[1];
            if dot_val > 1.0e-13 {
                adj[lf.owner].push(nei);
                in_deg[nei] += 1;
            } else if dot_val < -1.0e-13 {
                adj[nei].push(lf.owner);
                in_deg[lf.owner] += 1;
            }
        }
    }
    let mut queue = VecDeque::new();
    for (c, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(c);
        }
    }
    let mut order = Vec::with_capacity(n2d);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if order.len() != n2d {
        return Err(NeutronicsError::InvalidInput(
            "cyclic lateral face dependency in HexZMesh (e.g. periodic sector120)"
                .to_string(),
        ));
    }
    Ok(order)
}

// Core DGFEM-P1 local 4x4 kernel & parallel group sweep

/// Allocation-free `3x3` linear solve with partial pivoting for the inner `DGFEM-P1` kernel.
#[inline]
fn solve_3x3_inline(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        let inv = if diag.abs() > 1.0e-300 {
            1.0 / diag
        } else {
            0.0
        };
        for r in (col + 1)..3 {
            let f = a[r][col] * inv;
            if f != 0.0 {
                let (top, bot) = a.split_at_mut(r);
                for (dst, &src) in bot[0][col..3].iter_mut().zip(&top[col][col..3]) {
                    *dst -= f * src;
                }
                b[r] -= f * b[col];
            }
        }
    }
    let x2 = if a[2][2].abs() > 1.0e-300 {
        b[2] / a[2][2]
    } else {
        0.0
    };
    let x1 = if a[1][1].abs() > 1.0e-300 {
        (b[1] - a[1][2] * x2) / a[1][1]
    } else {
        0.0
    };
    let x0 = if a[0][0].abs() > 1.0e-300 {
        (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0]
    } else {
        0.0
    };
    [x0, x1, x2]
}

/// Solves the local `4x4` `DGFEM-P1` angular-flux system on one extruded prism for one ordinate
/// and updates outgoing lateral and axial face traces (plus mean/gradient inflow/outflow terms).
#[allow(
    clippy::too_many_arguments,
    reason = "DGFEM-P1 inner prism solve reads precomputed 2D cell, axial plane, and incoming traces"
)]
#[inline]
fn solve_dgfem_prism(
    c2d_g: &Cell2dGeom,
    hz: f64,
    dir: [f64; 3],
    sig_t: f64,
    q: [f64; 4],
    lat_traces: &mut [[f64; 3]],
    ax_trace: &mut [f64; 3],
    sigma_out: f64,
) -> ([f64; 4], f64, f64) {
    let ap = c2d_g.area_cm2;
    let vol = ap * hz;
    let inv_s = 1.0 / c2d_g.scale_s;
    let h_ixx = hz * c2d_g.ixx;
    let h_ixy = hz * c2d_g.ixy;
    let h_iyy = hz * c2d_g.iyy;

    let mut a = [
        [sig_t * vol, 0.0, 0.0, 0.0],
        [-dir[0] * inv_s * vol, sig_t * h_ixx, sig_t * h_ixy, 0.0],
        [-dir[1] * inv_s * vol, sig_t * h_ixy, sig_t * h_iyy, 0.0],
        [-2.0 * dir[2] * ap, 0.0, 0.0, sig_t * vol * (1.0 / 3.0)],
    ];
    let mut b = [
        vol * q[0],
        h_ixx * q[1] + h_ixy * q[2],
        h_ixy * q[1] + h_iyy * q[2],
        (vol * (1.0 / 3.0)) * q[3],
    ];

    // Lateral faces
    for side in &c2d_g.sides {
        let omega = dir[0] * side.normal[0] + dir[1] * side.normal[1];
        let ae = side.length_cm * hz;
        let u = [1.0, side.p0_loc[0], side.p0_loc[1]];
        let v = [0.0, side.delta_loc[0], side.delta_loc[1]];
        if omega > 0.0 {
            let oa = omega * ae;
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] += oa * (u[i] * u[j] + (1.0 / 3.0) * v[i] * v[j]);
                }
            }
            a[3][3] += oa * (1.0 / 3.0);
        } else if omega < 0.0 && !side.is_boundary {
            let oa = (-omega) * ae;
            let inc = lat_traces[u32_to_usize(side.face2d)];
            for i in 0..3 {
                b[i] += oa * (u[i] * inc[0] + (1.0 / 3.0) * v[i] * inc[1]);
            }
            b[3] += oa * (1.0 / 3.0) * inc[2];
        }
    }

    // Axial faces: `ax_trace` enters holding the incoming face trace (`0` if boundary).
    let az = dir[2].abs();
    let oz_ap = az * ap;
    a[0][0] += oz_ap;
    a[0][3] += sigma_out * oz_ap;
    a[3][0] += sigma_out * oz_ap;
    a[3][3] += oz_ap;
    a[1][1] += az * c2d_g.ixx;
    a[1][2] += az * c2d_g.ixy;
    a[2][1] += az * c2d_g.ixy;
    a[2][2] += az * c2d_g.iyy;

    let sigma_in = -sigma_out;
    let bin = *ax_trace;
    b[0] += oz_ap * bin[0];
    b[3] += sigma_in * oz_ap * bin[0];
    b[1] += az * (c2d_g.ixx * bin[1] + c2d_g.ixy * bin[2]);
    b[2] += az * (c2d_g.ixy * bin[1] + c2d_g.iyy * bin[2]);

    let inv_a33 = if a[3][3].abs() > 1.0e-300 {
        1.0 / a[3][3]
    } else {
        0.0
    };
    let a33_eliminated_a00 = a[0][0] - a[0][3] * a[3][0] * inv_a33;
    let a33_eliminated_b0 = b[0] - a[0][3] * b[3] * inv_a33;
    let [c0, c1, c2] = solve_3x3_inline(
        [
            [a33_eliminated_a00, a[0][1], a[0][2]],
            [a[1][0], a[1][1], a[1][2]],
            [a[2][0], a[2][1], a[2][2]],
        ],
        [a33_eliminated_b0, b[1], b[2]],
    );
    let c3 = (b[3] - a[3][0] * c0) * inv_a33;
    let mut c = [c0, c1, c2, c3];
    {
        // Conservative linear-moment limiter: scale `(c1, c2, c3)` by the largest `alpha in [0, 1]`
        // that keeps `c0` and every outgoing face average non-negative while setting
        // `c0(alpha) = (1 - alpha) * c0_step + alpha * c0`, preserving exact row-0 balance `b[0]`
        // continuously as traces cross zero (avoiding P1/P0 chattering). A negative row-0 balance
        // `b[0] < 0` (truncated `P_N` scattering source pointing back up a steep attenuation) takes
        // the flat step `[b[0] / a00, 0, 0, 0]`: still conservative, and continuous with the
        // `b[0] -> 0+` limit (`alpha -> 0`). Skipping the limiter there made the sweep jump by the
        // full slope as `b[0]` changed sign and locked deep-shield fast-group cells into a
        // period-2 outer cycle (`S4`/`P3` accuracy pass, 2026-12-17).
        let c0_step = if a[0][0] > 0.0 { b[0] / a[0][0] } else { 0.0 };
        let mut min_v = c0.min(c0 + sigma_out * c3);
        for side in &c2d_g.sides {
            let omega = dir[0] * side.normal[0] + dir[1] * side.normal[1];
            if omega > 0.0 {
                let a0 = c0 + side.p0_loc[0] * c1 + side.p0_loc[1] * c2;
                if a0 < min_v {
                    min_v = a0;
                }
            }
        }
        if min_v < 0.0 {
            let alpha = if c0_step > 0.0 {
                ((c0_step / (c0_step - min_v)) * (1.0 - 1.0e-12)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            c = [
                (1.0 - alpha) * c0_step + alpha * c0,
                alpha * c1,
                alpha * c2,
                alpha * c3,
            ];
        }
    }

    // Emit outgoing lateral traces & update `ax_trace` in-place to the outgoing axial average `c0 + sigma_out * c3`.
    for side in &c2d_g.sides {
        let omega = dir[0] * side.normal[0] + dir[1] * side.normal[1];
        if omega > 0.0 {
            let a0 = c[0] + side.p0_loc[0] * c[1] + side.p0_loc[1] * c[2];
            let a_s = side.delta_loc[0] * c[1] + side.delta_loc[1] * c[2];
            lat_traces[u32_to_usize(side.face2d)] = [a0, a_s, c[3]];
        }
    }
    let ax_out0 = c[0] + sigma_out * c[3];
    *ax_trace = [ax_out0, c[1], c[2]];
    let ax_in0 = bin[0];
    (c, ax_in0, ax_out0)
}

// SnProblem: precomputed mesh/XS/scattering/CMFD workspace

// - structures section                                                               - //

/// Per-group scalar `CMFD` matrix and `IC(0)` preconditioner cached across `odCMFD` updates.
struct GroupCmfdData {
    mat: CsrMatrixF64,
    precond: ScalarPrecond,
}

// - types section                                                                    - //

/// Output of [`build_scaled_scatter_mats`]: `(cell_mat, mats_scaled, sig_t_eff)`.
type ScaledMatsBuild = (Vec<u32>, Vec<Vec<Vec<f64>>>, Vec<f64>);
/// Output of [`SnProblem::solve_impl`]: `(solution, optional angular flux, angles)`.
type SnSolveOut = (SnEigenSolution, Option<Vec<f64>>, Vec<DiscreteAngle>);

// - structures section                                                               - //

/// Per-thread scratch accumulator for angular moments and lateral/axial net face currents.
struct AngleGroupAcc {
    phi: Vec<[f64; 4]>,
    lat_j0: Vec<f64>,
    ax_j0: Vec<f64>,
    lat_buf: Vec<[f64; 3]>,
    ax_buf: Vec<[f64; 3]>,
    psi_w: Vec<f64>,
}

/// Precomputed mesh geometry, quadrature, topological sweep orders, and scaled scatter tables
/// for one 3D `DGFEM-P1` `S_N` eigenvalue problem.
struct SnProblem<'a> {
    mesh: &'a HexZMesh,
    xs: &'a MacroXsField,
    ng: usize,
    n_cells: usize,
    nz: usize,
    geom2d: Geom2dCache,
    angles: Vec<DiscreteAngle>,
    topo_orders: Vec<Vec<usize>>,
    n_moms: usize,
    l_max: usize,
    sig_t_eff: Vec<f64>,
    cell_mat: Vec<u32>,
    /// `mats[mat][l][dst * ng + src]` already multiplied by `(2l + 1)`!
    mats_scaled: Vec<Vec<Vec<f64>>>,
    pattern: MeshSparsityPattern,
    config: &'a SnConfig,
}

impl<'a> SnProblem<'a> {
    // constructors
    /// Validates mesh/XS/anisotropy compatibility and precomputes geometry, quadrature, sweep DAGs,
    /// and `(2l + 1)`-scaled scattering tables.
    fn build(
        mesh: &'a HexZMesh,
        xs: &'a MacroXsField,
        aniso: Option<&SnAnisoScatter>,
        config: &'a SnConfig,
    ) -> Result<Self, NeutronicsError> {
        mesh.validate_topology()?;
        let n_cells = mesh.num_cells();
        let ng = xs.n_groups;
        if xs.n_cells != n_cells || ng == 0 {
            return Err(NeutronicsError::InvalidInput(
                "MacroXsField length or group count mismatch with HexZMesh".to_string(),
            ));
        }
        let nz = mesh.nz();
        let geom2d = build_geom_2d_cache(mesh)?;
        let angles = build_quadrature(config.quadrature)?;
        let mut topo_orders = Vec::with_capacity(angles.len());
        for ang in &angles {
            topo_orders.push(build_2d_topo_order(&geom2d, ang.dir[0], ang.dir[1])?);
        }

        let l_max = config.scatter_order.max_l();
        let n_moms = config.scatter_order.n_moments();
        if matches!(
            config.scatter_order,
            SnScatterOrder::P1 | SnScatterOrder::P3
        ) {
            if let Some(an) = aniso {
                if an.n_groups != ng || an.l_max < l_max || an.cell_mat.len() != n_cells {
                    return Err(NeutronicsError::InvalidInput(
                        "SnAnisoScatter order/groups/cells insufficient for selected SnScatterOrder".to_string(),
                    ));
                }
            } else {
                return Err(NeutronicsError::InvalidInput(
                    "SnScatterOrder::P1/P3 requires explicit SnAnisoScatter tables"
                        .to_string(),
                ));
            }
        }

        let (cell_mat, mats_scaled, sig_t_eff) =
            build_scaled_scatter_mats(xs, aniso, config.scatter_order)?;
        let pattern = MeshSparsityPattern::build(mesh)?;

        Ok(Self {
            mesh,
            xs,
            ng,
            n_cells,
            nz,
            geom2d,
            angles,
            topo_orders,
            n_moms,
            l_max,
            sig_t_eff,
            cell_mat,
            mats_scaled,
            pattern,
            config,
        })
    }

    // functions
    /// Assembles the parallel per-cell real-SH moment source (fission for `m == 0` plus `P_0..P_L`
    /// in-scatter) for group `g`.
    fn build_group_source(
        &self,
        g: usize,
        keff: f64,
        fiss_dofs: &[[f64; 4]],
        phi_lm: &[Vec<[f64; 4]>],
        out_src: &mut [[f64; 4]],
    ) {
        let inv_k = 1.0 / keff;
        let ng = self.ng;
        let n_moms = self.n_moms;
        let l_max = self.l_max;
        out_src
            .par_chunks_mut(n_moms)
            .enumerate()
            .for_each(|(cell, dst_slice)| {
                let chi_g = self.xs.chi(cell, g);
                let mat = u32_to_usize(self.cell_mat[cell]);
                let tables = &self.mats_scaled[mat];
                for m in 0..n_moms {
                    let deg = moment_degree(m);
                    let row_off = g * ng;
                    let s_row = &tables[deg][row_off..row_off + ng];
                    let mut acc = if m == 0 {
                        let f = fiss_dofs[cell];
                        let w = chi_g * inv_k;
                        [w * f[0], w * f[1], w * f[2], w * f[3]]
                    } else {
                        [0.0; 4]
                    };
                    if deg <= l_max {
                        for (src_g, &sg) in s_row.iter().enumerate() {
                            if sg == 0.0 {
                                continue;
                            }
                            let p = phi_lm[src_g][cell * n_moms + m];
                            acc[0] += sg * p[0];
                            acc[1] += sg * p[1];
                            acc[2] += sg * p[2];
                            acc[3] += sg * p[3];
                        }
                    }
                    dst_slice[m] = acc;
                }
            });
    }

    /// Sweeps all discrete ordinates for group `g` in parallel along precomputed 2D/3D DAG orders,
    /// accumulating real-SH flux moments and optional net face currents.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "reuses preallocated per-worker accumulators across all groups and outers"
    )]
    fn sweep_single_group(
        &self,
        g: usize,
        src_lm: &[[f64; 4]],
        record_currents: bool,
        workers: &mut [AngleGroupAcc],
        phi_g_out: &mut [[f64; 4]],
        lat_j0_out: &mut [f64],
        ax_j0_out: &mut [f64],
        mut psi_g_out: Option<&mut [f64]>,
    ) {
        let n2d = self.geom2d.n2d;
        let nf2 = self.geom2d.lat_faces.len();
        let nz = self.nz;
        let n_moms = self.n_moms;
        let z_edges = self.mesh.z_edges();
        let ng = self.ng;
        let n_ang = self.angles.len();
        let n_workers = workers.len();
        let chunk = n_ang.div_ceil(n_workers).max(1);
        let capture_psi = psi_g_out.is_some();

        workers.par_iter_mut().enumerate().for_each(|(wid, acc)| {
            acc.phi.fill([0.0; 4]);
            if record_currents {
                acc.lat_j0.fill(0.0);
                acc.ax_j0.fill(0.0);
            }
            let a_start = wid * chunk;
            let a_end = ((wid + 1) * chunk).min(n_ang);
            let w_ang = a_end.saturating_sub(a_start);
            for m_idx in a_start..a_end {
                let m_local = m_idx - a_start;
                let ang = &self.angles[m_idx];
                let order = &self.topo_orders[m_idx];
                acc.ax_buf.fill([0.0; 3]);
                let upward = ang.dir[2] >= 0.0;
                let sigma_out = if upward { 1.0 } else { -1.0 };

                for step_z in 0..nz {
                    let iz = if upward { step_z } else { nz - 1 - step_z };
                    let hz = z_edges[iz + 1] - z_edges[iz];
                    acc.lat_buf.fill([0.0; 3]);

                    for &c2d in order {
                        let cell = iz * n2d + c2d;
                        let sig_t = self.sig_t_eff[cell * ng + g];
                        let s_base = cell * n_moms;
                        let mut q = [0.0_f64; 4];
                        for mom in 0..n_moms {
                            let r = ang.sh[mom];
                            let sm = src_lm[s_base + mom];
                            q[0] += r * sm[0];
                            q[1] += r * sm[1];
                            q[2] += r * sm[2];
                            q[3] += r * sm[3];
                        }
                        let c2d_g = &self.geom2d.cells[c2d];
                        let (c, ax_in0, ax_out0) = solve_dgfem_prism(
                            c2d_g,
                            hz,
                            ang.dir,
                            sig_t,
                            q,
                            &mut acc.lat_buf,
                            &mut acc.ax_buf[c2d],
                            sigma_out,
                        );
                        if capture_psi {
                            acc.psi_w[cell * w_ang + m_local] = c[0];
                        }
                        let p_base = cell * n_moms;
                        for mom in 0..n_moms {
                            let rw = ang.weight * ang.sh[mom];
                            acc.phi[p_base + mom][0] += rw * c[0];
                            acc.phi[p_base + mom][1] += rw * c[1];
                            acc.phi[p_base + mom][2] += rw * c[2];
                            acc.phi[p_base + mom][3] += rw * c[3];
                        }
                        if record_currents {
                            let ap = c2d_g.area_cm2;
                            let wz = ang.weight * ang.dir[2] * ap;
                            if upward {
                                if iz == 0 {
                                    acc.ax_j0[c2d] -= wz * ax_in0;
                                }
                                acc.ax_j0[(iz + 1) * n2d + c2d] += wz * ax_out0;
                            } else {
                                if iz == nz - 1 {
                                    acc.ax_j0[nz * n2d + c2d] += wz * ax_in0;
                                }
                                if iz == 0 {
                                    acc.ax_j0[c2d] -= wz * ax_out0;
                                } else {
                                    acc.ax_j0[iz * n2d + c2d] += wz * ax_out0;
                                }
                            }
                        }
                    }

                    if record_currents {
                        for (f2d, lf) in self.geom2d.lat_faces.iter().enumerate() {
                            let omega_own =
                                ang.dir[0] * lf.n_own[0] + ang.dir[1] * lf.n_own[1];
                            let psi_avg = if omega_own >= 0.0 || lf.neighbor.is_some() {
                                acc.lat_buf[f2d][0]
                            } else {
                                0.0
                            };
                            acc.lat_j0[iz * nf2 + f2d] +=
                                ang.weight * omega_own * lf.length_cm * hz * psi_avg;
                        }
                    }
                }
            }
        });

        let red_chunk = phi_g_out.len().div_ceil(n_workers).max(1);
        phi_g_out
            .par_chunks_mut(red_chunk)
            .enumerate()
            .for_each(|(c_idx, dst_chunk)| {
                let off = c_idx * red_chunk;
                let end = off + dst_chunk.len();
                dst_chunk.copy_from_slice(&workers[0].phi[off..end]);
                for w in &workers[1..] {
                    for (d, s) in dst_chunk.iter_mut().zip(&w.phi[off..end]) {
                        d[0] += s[0];
                        d[1] += s[1];
                        d[2] += s[2];
                        d[3] += s[3];
                    }
                }
            });
        if record_currents {
            lat_j0_out.copy_from_slice(&workers[0].lat_j0);
            ax_j0_out.copy_from_slice(&workers[0].ax_j0);
            for w in &workers[1..] {
                for (d, &s) in lat_j0_out.iter_mut().zip(&w.lat_j0) {
                    *d += s;
                }
                for (d, &s) in ax_j0_out.iter_mut().zip(&w.ax_j0) {
                    *d += s;
                }
            }
        }
        if let Some(ref mut dst) = psi_g_out {
            for (wid, w) in workers.iter().enumerate() {
                let a_start = wid * chunk;
                let a_end = ((wid + 1) * chunk).min(n_ang);
                let w_ang = a_end.saturating_sub(a_start);
                for cell in 0..self.n_cells {
                    for m_local in 0..w_ang {
                        let m_idx = a_start + m_local;
                        dst[(cell * n_ang + m_idx) * ng + g] =
                            w.psi_w[cell * w_ang + m_local];
                    }
                }
            }
        }
    }

    /// Computes cell-wise `4`-DOF fission source moments `sum_g nu_sig_f[c, g] * phi_0[c, g]`.
    fn compute_fission_dofs(&self, phi_lm: &[Vec<[f64; 4]>], fiss_dofs: &mut [[f64; 4]]) {
        let n_moms = self.n_moms;
        fiss_dofs.par_iter_mut().enumerate().for_each(|(cell, f)| {
            let nsf = self.xs.cell_nu_sig_f(cell);
            let mut acc = [0.0_f64; 4];
            for (g, &vg) in nsf.iter().enumerate() {
                if vg != 0.0 {
                    let p = phi_lm[g][cell * n_moms];
                    acc[0] += vg * p[0];
                    acc[1] += vg * p[1];
                    acc[2] += vg * p[2];
                    acc[3] += vg * p[3];
                }
            }
            *f = acc;
        });
    }

    /// Normalizes flux moments and optional face currents so integrated `|fiss_dofs[0] * V|` is `1.0`.
    fn normalize_phi_and_currents(
        &self,
        phi_lm: &mut [Vec<[f64; 4]>],
        fiss_dofs: &mut [[f64; 4]],
        lat_j0: Option<&mut [f64]>,
        ax_j0: Option<&mut [f64]>,
    ) -> f64 {
        self.compute_fission_dofs(phi_lm, fiss_dofs);
        let tot_f: f64 = fiss_dofs
            .iter()
            .zip(self.mesh.cell_volumes())
            .map(|(f, &v)| (f[0] * v).abs())
            .sum();
        if tot_f > 0.0 {
            let inv = 1.0 / tot_f;
            for pg in phi_lm.iter_mut() {
                for slot in pg.iter_mut() {
                    for d in slot.iter_mut() {
                        *d *= inv;
                    }
                }
            }
            if let Some(lj) = lat_j0 {
                for v in lj.iter_mut() {
                    *v *= inv;
                }
            }
            if let Some(aj) = ax_j0 {
                for v in aj.iter_mut() {
                    *v *= inv;
                }
            }
            self.compute_fission_dofs(phi_lm, fiss_dofs);
            return inv;
        }
        1.0
    }

    /// Computes max floored relative cell-mean scalar-flux and fission-source differences plus the
    /// worst `(cell, group, cur, old)` diagnostic tuple.
    fn compute_outer_diffs(
        &self,
        phi_lm: &[Vec<[f64; 4]>],
        fiss_dofs: &[[f64; 4]],
        prev_phi0: &[f64],
        prev_fiss0: &[f64],
    ) -> (f64, f64, usize, usize, f64, f64) {
        let ng = self.ng;
        let n_moms = self.n_moms;
        let mut phi_max = 1.0e-30_f64;
        for pg in phi_lm.iter().take(ng) {
            for slot in pg.chunks_exact(n_moms) {
                phi_max = phi_max.max(slot[0][0].abs());
            }
        }
        let phi_floor = 1.0e-4 * phi_max;
        let mut max_phi_diff = 0.0_f64;
        let mut worst_c = 0_usize;
        let mut worst_g = 0_usize;
        let mut worst_cur = 0.0_f64;
        let mut worst_old = 0.0_f64;
        for (c, prev_cell) in prev_phi0.chunks_exact(ng).enumerate() {
            for (g, &old) in prev_cell.iter().enumerate() {
                let cur = phi_lm[g][c * n_moms][0];
                let scale = cur.abs().max(old.abs()).max(phi_floor);
                let rel = (cur - old).abs() / scale;
                if rel > max_phi_diff {
                    max_phi_diff = rel;
                    worst_c = c;
                    worst_g = g;
                    worst_cur = cur;
                    worst_old = old;
                }
            }
        }
        let mut fiss_max = 1.0e-30_f64;
        for f in fiss_dofs {
            fiss_max = fiss_max.max(f[0].abs());
        }
        let fiss_floor = 1.0e-4 * fiss_max;
        let mut max_fiss_diff = 0.0_f64;
        for (f, &old) in fiss_dofs.iter().zip(prev_fiss0) {
            let cur = f[0];
            let scale = cur.abs().max(old.abs()).max(fiss_floor);
            max_fiss_diff = max_fiss_diff.max((cur - old).abs() / scale);
        }
        (
            max_phi_diff,
            max_fiss_diff,
            worst_c,
            worst_g,
            worst_cur / phi_max,
            worst_old / phi_max,
        )
    }

    /// Applies cell/group multiplicative `CMFD` prolongation ratios uniformly to all SH moments and
    /// `DGFEM` DOFs of each `(cell, group)`.
    fn apply_cmfd_scales(&self, phi_lm: &mut [Vec<[f64; 4]>], scale_cg: &[f64]) {
        let ng = self.ng;
        for (g, pg) in phi_lm.iter_mut().enumerate() {
            for (c, cell_moms) in pg.chunks_exact_mut(self.n_moms).enumerate() {
                let ratio = scale_cg[c * ng + g];
                for mom_dofs in cell_moms {
                    for d in mom_dofs.iter_mut() {
                        *d *= ratio;
                    }
                }
            }
        }
    }

    /// Runs the main `S_N` outer eigenvalue loop with optional `odCMFD` nonlinear acceleration.
    #[allow(
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "main S_N + CMFD outer eigenvalue loop with optional warm start and preallocated workers"
    )]
    fn solve_impl(
        &self,
        tol: &EigenTol,
        init_guess: Option<(&[f64], f64)>,
        capture_psi: bool,
    ) -> Result<SnSolveOut, NeutronicsError> {
        let nc = self.n_cells;
        let ng = self.ng;
        let nz = self.nz;
        let n2d = self.geom2d.n2d;
        let nf2 = self.geom2d.lat_faces.len();
        let n_ang = self.angles.len();
        let mut psi_cap = if capture_psi {
            Some(vec![0.0_f64; nc * n_ang * ng])
        } else {
            None
        };

        let mut phi_lm: Vec<Vec<[f64; 4]>> = vec![vec![[0.0; 4]; nc * self.n_moms]; ng];
        let valid_guess =
            init_guess.filter(|(p, k)| p.len() == nc * ng && *k > 0.0 && k.is_finite());
        let mut keff = if let Some((phi0_init, k_init)) = valid_guess {
            for (g, pg) in phi_lm.iter_mut().enumerate() {
                for (c, slot) in pg.chunks_exact_mut(self.n_moms).enumerate() {
                    slot[0][0] = phi0_init[c * ng + g];
                }
            }
            k_init
        } else {
            for (g, pg) in phi_lm.iter_mut().enumerate() {
                let init_v = (0..self.xs.n_cells)
                    .map(|c| self.xs.chi(c, g))
                    .sum::<f64>()
                    .max(1.0e-3);
                for slot in pg.chunks_exact_mut(self.n_moms) {
                    slot[0][0] = init_v;
                }
            }
            1.0_f64
        };
        let mut fiss_dofs = vec![[0.0_f64; 4]; nc];
        self.normalize_phi_and_currents(&mut phi_lm, &mut fiss_dofs, None, None);

        let mut src_lm = vec![[0.0_f64; 4]; nc * self.n_moms];
        let mut phi_g_new = vec![[0.0_f64; 4]; nc * self.n_moms];
        let mut lat_j0 = vec![0.0_f64; ng * nz * nf2];
        let mut ax_j0 = vec![0.0_f64; ng * (nz + 1) * n2d];
        let mut prev_phi0 = vec![0.0_f64; nc * ng];
        let mut prev_fiss0 = vec![0.0_f64; nc];

        // Fixed thread-count-independent angle-partition count preserves Gate 3 thread-invariant
        // FP64 reduction order (`ATOME-FP-CONTRACT`) and bounds scratch RAM on high-core hosts.
        let n_workers = 8_usize.min(self.angles.len()).max(1);
        let ang_chunk = self.angles.len().div_ceil(n_workers).max(1);
        let mut workers: Vec<AngleGroupAcc> = (0..n_workers)
            .map(|wid| {
                let a_start = wid * ang_chunk;
                let a_end = ((wid + 1) * ang_chunk).min(self.angles.len());
                let w_ang = a_end.saturating_sub(a_start);
                AngleGroupAcc {
                    phi: vec![[0.0; 4]; nc * self.n_moms],
                    lat_j0: vec![0.0; nz * nf2],
                    ax_j0: vec![0.0; (nz + 1) * n2d],
                    lat_buf: vec![[0.0; 3]; nf2],
                    ax_buf: vec![[0.0; 3]; n2d],
                    psi_w: if capture_psi {
                        vec![0.0; nc * w_ang]
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect();

        let mut total_sweeps = 0_usize;
        let mut outer_iters = 0_usize;
        let mut converged = false;

        let n_inner_sweeps = self.config.sweeps_per_outer.max(1);
        let cold_start = valid_guess.is_none();
        for outer in 0..self.config.max_outer {
            outer_iters = outer + 1;
            prev_fiss0
                .iter_mut()
                .zip(&fiss_dofs)
                .for_each(|(p, f)| *p = f[0]);
            for (c, prev_cell) in prev_phi0.chunks_exact_mut(ng).enumerate() {
                for (g, dst) in prev_cell.iter_mut().enumerate() {
                    *dst = phi_lm[g][c * self.n_moms][0];
                }
            }
            let k_prev = keff;

            let t_sw = std::time::Instant::now();
            let sweeps_this_outer = if outer == 0 && cold_start {
                n_inner_sweeps.max(2)
            } else {
                n_inner_sweeps
            };
            for sw in 0..sweeps_this_outer {
                total_sweeps += 1;
                let record_currents = sw + 1 == sweeps_this_outer;
                for g in 0..ng {
                    self.build_group_source(g, keff, &fiss_dofs, &phi_lm, &mut src_lm);
                    self.sweep_single_group(
                        g,
                        &src_lm,
                        record_currents,
                        &mut workers,
                        &mut phi_g_new,
                        &mut lat_j0[g * nz * nf2..(g + 1) * nz * nf2],
                        &mut ax_j0[g * (nz + 1) * n2d..(g + 1) * (nz + 1) * n2d],
                        if record_currents {
                            psi_cap.as_deref_mut()
                        } else {
                            None
                        },
                    );
                    phi_lm[g].copy_from_slice(&phi_g_new);
                }
                self.compute_fission_dofs(&phi_lm, &mut fiss_dofs);
            }
            let sweep_s = t_sw.elapsed().as_secs_f64();

            // Linearly rescale post-sweep flux and currents together before balance & CMFD.
            let norm_inv = self.normalize_phi_and_currents(
                &mut phi_lm,
                &mut fiss_dofs,
                Some(&mut lat_j0),
                Some(&mut ax_j0),
            );
            if let Some(psi) = psi_cap.as_deref_mut() {
                for v in psi.iter_mut() {
                    *v *= norm_inv;
                }
            }
            let (k_bal, _) =
                self.global_balance_keff(&phi_lm, &fiss_dofs, &lat_j0, &ax_j0);
            keff = k_bal;

            let dk_rel = (keff - k_prev).abs() / keff.max(1.0);
            let (max_phi_diff, max_fiss_diff, wc, wg, wcur, wold) =
                self.compute_outer_diffs(&phi_lm, &fiss_dofs, &prev_phi0, &prev_fiss0);
            let is_conv = (outer >= 2 || valid_guess.is_some())
                && dk_rel <= tol.k_tol
                && max_phi_diff <= tol.flux_tol
                && max_fiss_diff <= tol.fiss_tol;
            if is_conv {
                if self.config.verbose {
                    tracing::info!(
                        outer = outer_iters,
                        k = keff,
                        dk_pcm = (keff - k_prev) * 1.0e5,
                        dphi = max_phi_diff,
                        dfiss = max_fiss_diff,
                        sweep_s,
                        "SN outer converged"
                    );
                }
                converged = true;
                break;
            }

            let mut cmfd_s = 0.0_f64;
            let polish_sn = (outer >= 2 || valid_guess.is_some())
                && dk_rel <= tol.k_tol
                && max_fiss_diff <= tol.fiss_tol
                && max_phi_diff <= 10.0 * tol.flux_tol;
            if self.config.use_cmfd
                && !(outer == 0 && valid_guess.is_some())
                && !polish_sn
            {
                let t_cm = std::time::Instant::now();
                let (k_cmfd, scale_cg) =
                    self.cmfd_step(keff, &phi_lm, &lat_j0, &ax_j0)?;
                keff = k_cmfd;
                self.apply_cmfd_scales(&mut phi_lm, &scale_cg);
                self.normalize_phi_and_currents(&mut phi_lm, &mut fiss_dofs, None, None);
                cmfd_s = t_cm.elapsed().as_secs_f64();
            }
            if self.config.verbose {
                tracing::debug!(
                    outer = outer_iters,
                    k_bal,
                    k_cmfd = keff,
                    dk_pcm = (keff - k_prev) * 1.0e5,
                    dphi = max_phi_diff,
                    dfiss = max_fiss_diff,
                    worst_cell = wc,
                    worst_group = wg,
                    w_old = wold,
                    w_cur = wcur,
                    sweep_s,
                    cmfd_s,
                    "SN outer iteration"
                );
            }
        }

        let mut phi0 = vec![0.0_f64; nc * ng];
        for (c, phi_cell) in phi0.chunks_exact_mut(ng).enumerate() {
            for (g, dst) in phi_cell.iter_mut().enumerate() {
                *dst = phi_lm[g][c * self.n_moms][0];
            }
        }
        let face_j0 = self.pack_face_j0(&lat_j0, &ax_j0);
        let (_, leak_final) =
            self.global_balance_keff(&phi_lm, &fiss_dofs, &lat_j0, &ax_j0);

        Ok((
            SnEigenSolution {
                keff,
                phi0,
                face_j0,
                leakage_total: leak_final,
                outer_iters,
                total_sweeps,
                converged,
            },
            psi_cap,
            self.angles.clone(),
        ))
    }

    /// Returns `(keff, total_leakage)` from exact global neutron balance `P / (net_removal + leakage)`.
    fn global_balance_keff(
        &self,
        phi_lm: &[Vec<[f64; 4]>],
        fiss_dofs: &[[f64; 4]],
        lat_j0: &[f64],
        ax_j0: &[f64],
    ) -> (f64, f64) {
        let vols = self.mesh.cell_volumes();
        let ng = self.ng;
        let n_moms = self.n_moms;
        let n2d = self.geom2d.n2d;
        let nz = self.nz;
        let nf2 = self.geom2d.lat_faces.len();

        let p_tot: f64 = fiss_dofs.iter().zip(vols).map(|(f, &v)| f[0] * v).sum();

        let mut net_rem = 0.0_f64;
        let mat_col_sums: Vec<f64> = self
            .mats_scaled
            .iter()
            .flat_map(|m| {
                let s0 = &m[0];
                (0..ng).map(move |g| {
                    let mut sum = 0.0_f64;
                    for dst in 0..ng {
                        sum += s0[dst * ng + g];
                    }
                    sum
                })
            })
            .collect();
        for (c, &v) in vols.iter().enumerate() {
            let mat = u32_to_usize(self.cell_mat[c]);
            let cs_base = mat * ng;
            for g in 0..ng {
                let p = phi_lm[g][c * n_moms][0];
                let st = self.sig_t_eff[c * ng + g];
                net_rem += v * (st - mat_col_sums[cs_base + g]) * p;
            }
        }

        let mut leak = 0.0_f64;
        for g in 0..ng {
            let l_base = g * nz * nf2;
            for (f2d, lf) in self.geom2d.lat_faces.iter().enumerate() {
                if lf.neighbor.is_none() {
                    for iz in 0..nz {
                        leak += lat_j0[l_base + iz * nf2 + f2d];
                    }
                }
            }
            let a_base = g * (nz + 1) * n2d;
            for c2d in 0..n2d {
                leak += ax_j0[a_base + c2d];
                leak += ax_j0[a_base + nz * n2d + c2d];
            }
        }

        let loss = (net_rem + leak).max(1.0e-30);
        ((p_tot / loss).clamp(0.05, 10.0), leak)
    }

    /// Packs separate lateral and axial net face currents into flat `mesh.faces()` order `[f3d * ng + g]`.
    fn pack_face_j0(&self, lat_j0: &[f64], ax_j0: &[f64]) -> Vec<f64> {
        let ng = self.ng;
        let nz = self.nz;
        let n2d = self.geom2d.n2d;
        let nf2 = self.geom2d.lat_faces.len();
        let nf3 = self.mesh.faces().len();
        let mut out = vec![0.0_f64; nf3 * ng];
        for g in 0..ng {
            let l_base = g * nz * nf2;
            for (k, &f3_idx) in self.geom2d.lat_face_3d_idx.iter().enumerate() {
                out[f3_idx * ng + g] = lat_j0[l_base + k];
            }
            let a_base = g * (nz + 1) * n2d;
            for (k, &f3_idx) in self.geom2d.ax_face_3d_idx.iter().enumerate() {
                out[f3_idx * ng + g] = ax_j0[a_base + k];
            }
        }
        out
    }

    /// Performs one multigroup + `1G` `IC(0)`-Wielandt `odCMFD` update and returns `(k_cmfd, scales)`.
    #[allow(
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "multigroup + 1G IC(0)-Wielandt odCMFD step with parallel per-group M-matrices"
    )]
    fn cmfd_step(
        &self,
        keff_init: f64,
        phi_lm: &[Vec<[f64; 4]>],
        lat_j0: &[f64],
        ax_j0: &[f64],
    ) -> Result<(f64, Vec<f64>), NeutronicsError> {
        let nc = self.n_cells;
        let ng = self.ng;
        let faces = self.mesh.faces();
        let vols = self.mesh.cell_volumes();
        let pat_indptr = self.pattern.indptr();
        let pat_indices = self.pattern.indices();
        let nnz = pat_indices.len();

        let face_j0 = self.pack_face_j0(lat_j0, ax_j0);
        let mut phi_mg = vec![0.0_f64; nc * ng];
        for (c, dst_cell) in phi_mg.chunks_exact_mut(ng).enumerate() {
            for (g, dst) in dst_cell.iter_mut().enumerate() {
                *dst = phi_lm[g][c * self.n_moms][0].max(1.0e-30);
            }
        }

        let mut a_faces = vec![0.0_f64; faces.len() * ng];
        let mut b_faces = vec![0.0_f64; faces.len() * ng];
        let theta = self.config.od_cmfd_theta.max(0.0);

        for g in 0..ng {
            let mut phi_g_max = 0.0_f64;
            for c in 0..nc {
                phi_g_max = phi_g_max.max(phi_mg[c * ng + g]);
            }
            let safe_phi_floor = 1.0e-20 * phi_g_max.max(1.0e-30);
            for (f_idx, f) in faces.iter().enumerate() {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let j_int = face_j0[f_idx * ng + g];
                let i = f.owner;
                let pi = phi_mg[i * ng + g];
                match f.kind {
                    FaceKind::Interior {
                        neighbor,
                        d_neighbor_cm,
                    } => {
                        let pj = phi_mg[neighbor * ng + g];
                        let d0_i = self.xs.d0(i, g).max(1.0e-6);
                        let d0_j = self.xs.d0(neighbor, g).max(1.0e-6);
                        let h_f = f.d_owner_cm + d_neighbor_cm;
                        let d_od_i = d0_i + theta * h_f;
                        let d_od_j = d0_j + theta * h_f;
                        let tau_raw =
                            f.area_cm2 / (f.d_owner_cm / d_od_i + d_neighbor_cm / d_od_j);
                        let raw_dh = (tau_raw * (pi - pj) - j_int) / (pi + pj);
                        let (d_eff, dh) = if pi < safe_phi_floor || pj < safe_phi_floor {
                            (tau_raw, raw_dh.clamp(-0.95 * tau_raw, 0.95 * tau_raw))
                        } else {
                            consistent_face_coupling_f64(tau_raw, raw_dh, j_int, pi, pj)
                        };
                        a_faces[f_idx * ng + g] = d_eff - dh;
                        b_faces[f_idx * ng + g] = d_eff + dh;
                    }
                    FaceKind::Boundary(_) => {
                        a_faces[f_idx * ng + g] = if pi < safe_phi_floor {
                            (j_int / safe_phi_floor).clamp(0.0, 100.0 * f.area_cm2)
                        } else {
                            (j_int / pi).max(0.0)
                        };
                    }
                }
            }
        }

        // Build per-group M-matrices and symmetric-part IC(0) preconditioners in parallel across `0..ng`.
        let g_ops: Vec<GroupCmfdData> = (0..ng)
            .into_par_iter()
            .map(|g| {
                let mut vals = vec![0.0_f64; nnz];
                let mut sym_vals = vec![0.0_f64; nnz];
                for (c, &v) in vols.iter().enumerate() {
                    let diag_slot = self.pattern.diag_slot(c);
                    let sig_t = self.xs.sig_t(c, g);
                    let s_gg = self.xs.sig_s0_cell(c).diag_entry(g);
                    let term = v * (sig_t - s_gg).max(1.0e-12);
                    vals[diag_slot] += term;
                    sym_vals[diag_slot] += term;
                }
                for (f_idx, (f, slot)) in
                    faces.iter().zip(self.pattern.face_slots()).enumerate()
                {
                    if f.area_cm2 == 0.0 {
                        continue;
                    }
                    let af = a_faces[f_idx * ng + g];
                    let bf = b_faces[f_idx * ng + g];
                    match (&f.kind, *slot) {
                        (
                            FaceKind::Interior { .. },
                            crate::sp3::FaceSparsitySlots::Interior {
                                k_ii,
                                k_jj,
                                k_ij,
                                k_ji,
                            },
                        ) => {
                            let sym = f64::midpoint(af, bf);
                            vals[k_ii] += af;
                            vals[k_jj] += bf;
                            vals[k_ij] -= bf;
                            vals[k_ji] -= af;
                            sym_vals[k_ii] += sym;
                            sym_vals[k_jj] += sym;
                            sym_vals[k_ij] -= sym;
                            sym_vals[k_ji] -= sym;
                        }
                        (
                            FaceKind::Boundary(_),
                            crate::sp3::FaceSparsitySlots::Boundary { k_ii },
                        ) => {
                            vals[k_ii] += af;
                            sym_vals[k_ii] += af;
                        }
                        _ => {}
                    }
                }
                let n32 = usize_to_u32(nc)?;
                let mat = CsrMatrixF64 {
                    n_rows: n32,
                    n_cols: n32,
                    indptr: pat_indptr.to_vec(),
                    indices: pat_indices.to_vec(),
                    values: vals,
                };
                let sym_mat = CsrMatrixF64 {
                    n_rows: n32,
                    n_cols: n32,
                    indptr: pat_indptr.to_vec(),
                    indices: pat_indices.to_vec(),
                    values: sym_vals,
                };
                let precond = ScalarPrecond::build_validated(&sym_mat, PrecondKind::Ic0)?;
                Ok(GroupCmfdData { mat, precond })
            })
            .collect::<Result<Vec<_>, NeutronicsError>>()?;

        // 1G rebalance -> multigroup Gauss-Seidel sweep(s) -> 1G rebalance
        let mut k_cmfd = self.solve_1g_ic0(keff_init, &a_faces, &b_faces, &mut phi_mg)?;
        let mut fiss_mg = vec![0.0_f64; nc];
        let mut rhs_g = vec![0.0_f64; nc];
        let mut x_g = vec![0.0_f64; nc];
        let n_mg_sweeps = 2_usize;

        for _sweep in 0..n_mg_sweeps {
            for (c, f_out) in fiss_mg.iter_mut().enumerate() {
                let mut f_val = 0.0_f64;
                let nsf_c = self.xs.cell_nu_sig_f(c);
                for g in 0..ng {
                    f_val += nsf_c[g] * phi_mg[c * ng + g];
                }
                *f_out = f_val;
            }
            let inv_k = 1.0 / k_cmfd;
            for (g, g_op) in g_ops.iter().enumerate() {
                for (c, &f_val) in fiss_mg.iter().enumerate() {
                    let mat = u32_to_usize(self.cell_mat[c]);
                    let s_row = &self.mats_scaled[mat][0][g * ng..(g + 1) * ng];
                    let mut s_off = 0.0_f64;
                    for (src_g, &val) in s_row.iter().enumerate() {
                        if src_g != g && val != 0.0 {
                            s_off += val * phi_mg[c * ng + src_g];
                        }
                    }
                    rhs_g[c] = vols[c] * (self.xs.chi(c, g) * inv_k * f_val + s_off);
                    x_g[c] = phi_mg[c * ng + g];
                }
                bicgstab_csr_precond(
                    &g_op.mat,
                    &g_op.precond,
                    &rhs_g,
                    &mut x_g,
                    1.0e-5,
                    60,
                );
                for (c, &xv) in x_g.iter().enumerate() {
                    phi_mg[c * ng + g] = xv.max(1.0e-30);
                }
            }
            k_cmfd = self.solve_1g_ic0(k_cmfd, &a_faces, &b_faces, &mut phi_mg)?;
        }

        let omega = if self.config.d_hat_damping >= 0.999 {
            1.0
        } else {
            self.config.d_hat_damping.clamp(0.1, 1.0)
        };
        let mut scales = vec![1.0_f64; nc * ng];
        for (c, sc_cell) in scales.chunks_exact_mut(ng).enumerate() {
            for (g, dst) in sc_cell.iter_mut().enumerate() {
                let raw_p = phi_lm[g][c * self.n_moms][0];
                if raw_p > 1.0e-30 {
                    let raw_ratio = (phi_mg[c * ng + g] / raw_p).clamp(0.1, 10.0);
                    *dst = 1.0 + omega * (raw_ratio - 1.0);
                }
            }
        }
        Ok((k_cmfd, scales))
    }

    /// Condenses the `1G` `CMFD` operator from multigroup face couplings and solves its fundamental
    /// mode via `IC(0)`-preconditioned Wielandt iteration.
    #[allow(
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "condenses 1G CMFD operator and solves fundamental eigenmode via IC(0)-preconditioned Wielandt iteration"
    )]
    fn solve_1g_ic0(
        &self,
        k_est: f64,
        a_faces: &[f64],
        b_faces: &[f64],
        phi_buf: &mut [f64],
    ) -> Result<f64, NeutronicsError> {
        let nc = self.n_cells;
        let ng = self.ng;
        let faces = self.mesh.faces();
        let vols = self.mesh.cell_volumes();
        let pat_indptr = self.pattern.indptr();
        let pat_indices = self.pattern.indices();
        let nnz = pat_indices.len();

        let mut phi_1g = vec![0.0_f64; nc];
        let mut diag_f_1g = vec![0.0_f64; nc];
        let mut vals_1g = vec![0.0_f64; nnz];
        let mut sym_vals_1g = vec![0.0_f64; nnz];
        for (c, &v) in vols.iter().enumerate() {
            let mut p_sum = 0.0_f64;
            let mut f_sum = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            let mat = u32_to_usize(self.cell_mat[c]);
            let s0 = &self.mats_scaled[mat][0];
            for g in 0..ng {
                let p = phi_buf[c * ng + g];
                p_sum += p;
                f_sum += self.xs.nu_sig_f(c, g) * p;
                let mut col_sum = 0.0_f64;
                for dst in 0..ng {
                    col_sum += s0[dst * ng + g];
                }
                abs_sum += (self.sig_t_eff[c * ng + g] - col_sum) * p;
            }
            let p_safe = p_sum.max(1.0e-30);
            phi_1g[c] = p_safe;
            diag_f_1g[c] = (v * f_sum) / p_safe;
            let d_term = (v * abs_sum) / p_safe;
            let d_slot = self.pattern.diag_slot(c);
            vals_1g[d_slot] += d_term;
            sym_vals_1g[d_slot] += d_term;
        }
        for (f_idx, (f, slot)) in faces.iter().zip(self.pattern.face_slots()).enumerate()
        {
            if f.area_cm2 == 0.0 {
                continue;
            }
            let i = f.owner;
            let pi_1g = phi_1g[i];
            match (&f.kind, *slot) {
                (
                    &FaceKind::Interior { neighbor, .. },
                    crate::sp3::FaceSparsitySlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    },
                ) => {
                    let pj_1g = phi_1g[neighbor];
                    let mut num_a = 0.0_f64;
                    let mut num_b = 0.0_f64;
                    for g in 0..ng {
                        num_a += a_faces[f_idx * ng + g] * phi_buf[i * ng + g];
                        num_b += b_faces[f_idx * ng + g] * phi_buf[neighbor * ng + g];
                    }
                    let a1 = num_a / pi_1g;
                    let b1 = num_b / pj_1g;
                    let sym = f64::midpoint(a1, b1);
                    vals_1g[k_ii] += a1;
                    vals_1g[k_jj] += b1;
                    vals_1g[k_ij] -= b1;
                    vals_1g[k_ji] -= a1;
                    sym_vals_1g[k_ii] += sym;
                    sym_vals_1g[k_jj] += sym;
                    sym_vals_1g[k_ij] -= sym;
                    sym_vals_1g[k_ji] -= sym;
                }
                (
                    FaceKind::Boundary(_),
                    crate::sp3::FaceSparsitySlots::Boundary { k_ii },
                ) => {
                    let mut num_a = 0.0_f64;
                    for g in 0..ng {
                        num_a += a_faces[f_idx * ng + g] * phi_buf[i * ng + g];
                    }
                    let a1 = num_a / pi_1g;
                    vals_1g[k_ii] += a1;
                    sym_vals_1g[k_ii] += a1;
                }
                _ => {}
            }
        }
        let n32 = usize_to_u32(nc)?;
        let sym_mat = CsrMatrixF64 {
            n_rows: n32,
            n_cols: n32,
            indptr: pat_indptr.to_vec(),
            indices: pat_indices.to_vec(),
            values: sym_vals_1g,
        };
        let precond = ScalarPrecond::build_validated(&sym_mat, PrecondKind::Ic0)?;
        let mut m_shifted = CsrMatrixF64 {
            n_rows: n32,
            n_cols: n32,
            indptr: pat_indptr.to_vec(),
            indices: pat_indices.to_vec(),
            values: vals_1g.clone(),
        };

        let mut q = vec![0.0_f64; nc];
        for c in 0..nc {
            q[c] = diag_f_1g[c] * phi_1g[c];
        }
        let q0_norm = dot(&q, &q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Ok(k_est);
        }
        let mut phi: Vec<f64> = phi_1g.iter().map(|&p| p / q0_norm).collect();
        for qv in &mut q {
            *qv /= q0_norm;
        }
        let mut y = vec![0.0_f64; nc];
        let mut q_new = vec![0.0_f64; nc];
        let mut k = k_est;

        for iter in 0..25 {
            let mut inv_ks = if iter == 0 {
                0.0
            } else {
                (1.0 / k - 0.08).max(0.0)
            };
            let run_step = |shift: f64,
                            y_buf: &mut [f64],
                            mat_buf: &mut CsrMatrixF64|
             -> (f64, Vec<f64>) {
                mat_buf.values.copy_from_slice(&vals_1g);
                if shift > 0.0 {
                    for (c, &df) in diag_f_1g.iter().enumerate() {
                        mat_buf.values[self.pattern.diag_slot(c)] -= shift * df;
                    }
                }
                let denom_est = (1.0 / k - shift).max(0.02);
                for (yc, &pc) in y_buf.iter_mut().zip(&phi) {
                    *yc = pc / denom_est;
                }
                bicgstab_csr_precond(mat_buf, &precond, &q, y_buf, 1.0e-5, 60);
                let mut q_out = vec![0.0_f64; nc];
                for (qo, (&df, &yc)) in
                    q_out.iter_mut().zip(diag_f_1g.iter().zip(y_buf.iter()))
                {
                    *qo = df * yc;
                }
                let qq = dot(&q, &q);
                let qqn = dot(&q, &q_out);
                let k_cand = if qqn > 0.0 && qqn.is_finite() {
                    1.0 / (shift + qq / qqn)
                } else {
                    f64::NAN
                };
                (k_cand, q_out)
            };

            let (mut k_new, mut q_cand) = run_step(inv_ks, &mut y, &mut m_shifted);
            if (!k_new.is_finite() || !(0.05..=10.0).contains(&k_new)) && inv_ks > 0.0 {
                inv_ks = 0.0;
                (k_new, q_cand) = run_step(0.0, &mut y, &mut m_shifted);
            }
            if !k_new.is_finite() || !(0.05..=10.0).contains(&k_new) {
                break;
            }
            q_new.copy_from_slice(&q_cand);
            let qn_norm = dot(&q_new, &q_new).sqrt();
            if qn_norm <= 1.0e-30 || !qn_norm.is_finite() {
                break;
            }
            let inv_qn = 1.0 / qn_norm;
            let mut dq_sq = 0.0_f64;
            for c in 0..nc {
                let qv = q_new[c] * inv_qn;
                let dq = qv - q[c];
                dq_sq += dq * dq;
                q[c] = qv;
                phi[c] = y[c] * inv_qn;
            }
            let dk_rel = (k_new - k).abs() / k_new.max(1.0e-12);
            k = k_new;
            if dk_rel < 1.0e-8 && dq_sq.sqrt() < 1.0e-7 {
                break;
            }
        }

        let f_old: f64 = diag_f_1g.iter().zip(&phi_1g).map(|(f, p)| f * p).sum();
        let f_new: f64 = diag_f_1g.iter().zip(&phi).map(|(f, p)| f * p).sum();
        let norm_1g = if f_new.abs() > 1.0e-30 {
            f_old / f_new
        } else {
            1.0
        };
        for (c, (&pn, &po)) in phi.iter().zip(&phi_1g).enumerate() {
            let ratio = ((pn * norm_1g) / po).clamp(0.2, 5.0);
            for dst in &mut phi_buf[c * ng..(c + 1) * ng] {
                *dst *= ratio;
            }
        }
        Ok(k)
    }
}

// - functions section                                                                - //

/// Right-preconditioned `BiCGSTAB` on a square `CsrMatrixF64`.
fn bicgstab_csr_precond(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
) {
    let n = b.len();
    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        x.fill(0.0);
        return;
    }
    let brk_tol = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);
    let mut ax = vec![0.0_f64; n];
    p1_matvec(mat, x, &mut ax);
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
    let r0_norm = dot(&r, &r).sqrt();
    let abs_tol = (tol * r0_norm).max(1.0e-12 * b_norm);
    if r0_norm <= 1.0e-12 * b_norm {
        return;
    }
    let r_hat = r.clone();
    let mut p = r.clone();
    let mut y = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut t = vec![0.0_f64; n];
    let mut rho_old = dot(&r_hat, &r);

    for _ in 0..max_iter {
        if rho_old.abs() <= brk_tol || !rho_old.is_finite() {
            break;
        }
        precond.apply(&p, &mut y);
        p1_matvec(mat, &y, &mut v);
        let denom = dot(&r_hat, &v);
        if denom.abs() <= brk_tol || !denom.is_finite() {
            break;
        }
        let alpha = rho_old / denom;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if dot(&s, &s).sqrt() <= abs_tol {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return;
        }
        precond.apply(&s, &mut z);
        p1_matvec(mat, &z, &mut t);
        let tt = dot(&t, &t);
        if tt <= brk_tol || !tt.is_finite() {
            break;
        }
        let omega = dot(&t, &s) / tt;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() <= abs_tol || omega.abs() <= 1.0e-30 {
            return;
        }
        let rho_new = dot(&r_hat, &r);
        let beta = (rho_new / rho_old) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        rho_old = rho_new;
    }
}

/// Deduplicates per-cell scattering tables into `(cell_mat, mats_scaled, sig_t_eff)` with
/// `(2l + 1)` Legendre factors pre-multiplied and transport-corrected diagonal in `P0Transport`.
#[allow(
    clippy::too_many_lines,
    reason = "deduplicates per-cell P0 and consistent Sigma_t1-adjusted P1/P3 scattering tables"
)]
fn build_scaled_scatter_mats(
    xs: &MacroXsField,
    aniso: Option<&SnAnisoScatter>,
    order: SnScatterOrder,
) -> Result<ScaledMatsBuild, NeutronicsError> {
    type KeyPn = (u32, Vec<u64>);
    let ng = xs.n_groups;
    let nc = xs.n_cells;
    let l_max = order.max_l();
    let mut sig_t_eff = xs.expand_state_array(xs.state_sig_t(), ng);

    if matches!(order, SnScatterOrder::P0Transport) {
        // Deduplicate by s0 CSR bit-pattern + (sig_t - sig_tr) adjustment on the diagonal.
        type KeyP0 = (Vec<u32>, Vec<u32>, Vec<u64>, Vec<u64>);
        let mut map: std::collections::HashMap<KeyP0, u32> =
            std::collections::HashMap::new();
        let mut cell_mat = Vec::with_capacity(nc);
        let mut mats = Vec::new();
        for c in 0..nc {
            let s0_csr = xs.sig_s0_cell(c);
            let st_c = xs.cell_sig_t(c);
            let str_c = xs.cell_sig_tr(c);
            let mut diag_adj = Vec::with_capacity(ng);
            for g in 0..ng {
                let st = st_c[g];
                let str_g = str_c[g];
                let st_eff = if str_g > 0.0 && str_g.is_finite() {
                    str_g
                } else {
                    st
                };
                sig_t_eff[c * ng + g] = st_eff;
                diag_adj.push((st - st_eff).to_bits());
            }
            let val_bits: Vec<u64> = s0_csr.values.iter().map(|v| v.to_bits()).collect();
            let key = (
                s0_csr.indptr.clone(),
                s0_csr.indices.clone(),
                val_bits,
                diag_adj,
            );
            let mid = if let Some(&id) = map.get(&key) {
                id
            } else {
                let id = usize_to_u32(mats.len())?;
                let mut dense0 = vec![0.0_f64; ng * ng];
                for dst in 0..ng {
                    let (rs, re) = csr_row_range(&s0_csr.indptr, dst);
                    for (&src_u, &v) in
                        s0_csr.indices[rs..re].iter().zip(&s0_csr.values[rs..re])
                    {
                        dense0[dst * ng + u32_to_usize(src_u)] = v;
                    }
                    let d_tr = st_c[dst] - sig_t_eff[c * ng + dst];
                    dense0[dst * ng + dst] -= d_tr;
                }
                mats.push(vec![dense0]);
                map.insert(key, id);
                id
            };
            cell_mat.push(mid);
        }
        return Ok((cell_mat, mats, sig_t_eff));
    }

    let an = aniso.ok_or_else(|| {
        NeutronicsError::InvalidInput(
            "SnScatterOrder::P1/P3 requires SnAnisoScatter".to_string(),
        )
    })?;
    let mut s1_out_by_mat = Vec::with_capacity(an.mats.len());
    let mut base_scaled = Vec::with_capacity(an.mats.len());
    for m_tabs in &an.mats {
        let mut s1_out = vec![0.0_f64; ng];
        let s1 = &m_tabs[1];
        for g in 0..ng {
            let mut acc = 0.0_f64;
            for dst in 0..ng {
                acc += s1[dst * ng + g];
            }
            s1_out[g] = acc;
        }
        s1_out_by_mat.push(s1_out);

        let mut s_list = Vec::with_capacity(l_max + 1);
        for (l, tbl) in m_tabs.iter().enumerate().take(l_max + 1) {
            let factor = usize_to_f64(2 * l + 1);
            let scaled: Vec<f64> = tbl.iter().map(|&v| factor * v).collect();
            s_list.push(scaled);
        }
        base_scaled.push(s_list);
    }

    // Apply consistent current-weighted Sigma_{t1} correction when `xs.sig_tr != xs.sig_t - s1_out`:
    // subtract the same `delta_t = sig_t - sig_t_j` from both `sig_t_eff` and `s0[g, g]`.
    let mut key_map: std::collections::HashMap<KeyPn, u32> =
        std::collections::HashMap::new();
    let mut cell_mat = Vec::with_capacity(nc);
    let mut mats_scaled = Vec::new();
    let mut delta_g = vec![0.0_f64; ng];
    let mut delta_bits = vec![0_u64; ng];
    for c in 0..nc {
        let base_id = an.cell_mat[c];
        let base_u = u32_to_usize(base_id);
        let s0_base = &an.mats[base_u][0];
        let s1_out = &s1_out_by_mat[base_u];
        let st_c = xs.cell_sig_t(c);
        let str_c = xs.cell_sig_tr(c);
        for g in 0..ng {
            let st = st_c[g];
            let str_v = str_c[g];
            let sig_t_j = str_v + s1_out[g];
            let dt = if str_v > 0.0
                && sig_t_j.is_finite()
                && (sig_t_j - st).abs() > 1.0e-12 * st
            {
                let s0_diag = s0_base[g * ng + g];
                (st - sig_t_j).clamp(-0.5 * st, s0_diag.min(0.8 * st))
            } else {
                0.0
            };
            sig_t_eff[c * ng + g] = st - dt;
            delta_g[g] = dt;
            delta_bits[g] = dt.to_bits();
        }
        let key = (base_id, delta_bits.clone());
        let mid = if let Some(&id) = key_map.get(&key) {
            id
        } else {
            let id = usize_to_u32(mats_scaled.len())?;
            let mut m_copy = base_scaled[base_u].clone();
            for (g, &dt) in delta_g.iter().enumerate() {
                if dt != 0.0 {
                    m_copy[0][g * ng + g] -= dt;
                }
            }
            mats_scaled.push(m_copy);
            key_map.insert(key, id);
            id
        };
        cell_mat.push(mid);
    }
    Ok((cell_mat, mats_scaled, sig_t_eff))
}
